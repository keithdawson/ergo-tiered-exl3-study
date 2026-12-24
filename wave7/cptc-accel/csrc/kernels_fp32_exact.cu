// Study-only bit-exact FP32 fused Viterbi CUDA kernels matching Wave 6B cptc_lib._viterbi.
// MUST be compiled with: nvcc -O3 --fmad=false (NO --use_fast_math, NO FMA contraction).
//
// v2 optimizations (strictly bit-exact IEEE-754 FP32):
//   - K=2,3,4 preload uint32_t packed half2 LUT values into registers ONCE before Pass 1,
//     eliminating 100% of per-step L2 LUT traffic (~17.18 GB per N=256).
//   - Loop-dependent xor/xor PTX barrier before cvt.f32.f16 prevents ptxas from CSE'ing/
//     hoisting half2->float2 conversions out of the step loop (which otherwise expands
//     32 half2 regs into 64 float regs and spills 200-256 B to local memory).
//     step_i0_pass1/2 read directly via __ldg so they cannot CSE with the main loop.
//   - Bit-packed history buffers (temp_edges):
//       K=1: 1 bit/edge  (8 edges/byte, ballot)
//       K=2: 2 bits/edge (4 edges/byte, warp-shuffle packed uint32_t stores) -> 4x smaller
//       K=3,4: 4 bits/edge (2 edges/byte, nibble-packed uint8_t stores)      -> 2x smaller
//       K=5,6: 8 bits/edge (1 edge/byte)
//   - Peeled i=0 and peeled c=0, branchless split Pass 1 (no history write for i<L/2),
//     base-pointer prv_j = prv + (out >> K) with constant stride folded into LDS offsets,
//     vectorized float2 SMEM cost writes (STS.64), 32-bit intra-tile row_off.
//   - K=2 writes temp_edges immediately inside the first j loop before __syncthreads(),
//     eliminating the next_b[NP] register array and overlapping store latency with barrier.
//   - Empirically tuned thread counts on RTX 4090 (SM89):
//       K=2: NT=1024 (64 regs/thr, minimal 16/12/36 B spill)
//       K=3: NT=512  (128 regs/thr, 0/0/0 B spill, beats production FP16 mul1!)
//       K=4: NT=512  (128 regs/thr, 0/0/0 B spill, ~3% of production FP16 mul1!)
//
// Arithmetic: explicit IEEE-754 FP32 round-to-nearest-even intrinsics:
//   d = __fsub_rn(w, v)          // matches (x - lut)
//   e = __fmul_rn(d, d)          // matches .square_()
//   c = __fadd_rn(e, prev)       // matches .add_(best)
//
// Tie-breaking (100% identical to PyTorch min(dim=1) + argmin(dim=1)):
//   - Predecessor loop scans ascending h = 0..2^K-1, strict `<` update.
//   - Pass 1 terminal argmin minimizes (float cost, int state) lexicographically, where
//     state = (best_h << (16 - K)) | out.
//   - Pass 2 enforces init_hi = seam & (edges - 1):
//       step 0: only h such that (state >> K) == init_hi are finite (all others +Inf).
//       terminal: only edge out == init_hi; Pass 2 backward starts directly at init_hi.

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#ifndef F_INF
#define F_INF __int_as_float(0x7f800000)
#endif

__host__ __device__ constexpr int fp32_num_threads(int K)
{
    if (K == 2) return 1024;
    if (K == 3 || K == 4) return 512;
    return 512;
}

__host__ __device__ constexpr int fp32_edges_per_byte(int K)
{
    if (K == 1) return 8;
    if (K == 2) return 4;
    if (K == 3 || K == 4) return 2;
    return 1;
}

// Unpack packed half2 into two exact IEEE-754 FP32 values inside the DP loop.
// The volatile xor-by-loop_var pair is a semantic identity ((p ^ i) ^ i == p) that
// prevents ptxas from CSE'ing/hoisting cvt.f32.f16 across iterations or loops.
__device__ __forceinline__ float2 unpack_h2_in_loop(uint32_t packed, int loop_var)
{
    uint32_t t;
    float x, y;
    asm volatile("xor.b32 %0, %1, %2;" : "=r"(t) : "r"(packed), "r"(loop_var));
    asm volatile("xor.b32 %0, %1, %2;" : "=r"(t) : "r"(t), "r"(loop_var));
    asm volatile("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\tcvt.f32.f16 %0, lo;\n\tcvt.f32.f16 %1, hi;\n\t}"
        : "=f"(x), "=f"(y) : "r"(t));
    return make_float2(x, y);
}

__device__ __forceinline__ void fp32_reduce_min_state(
    float& best_c, int& best_s, float other_c, int other_s)
{
    if (other_c < best_c || (other_c == best_c && other_s < best_s))
    {
        best_c = other_c;
        best_s = other_s;
    }
}

template <int K, int edges>
__device__ __forceinline__ int read_hist_branch(const uint8_t* temp_edges, int ri, int e)
{
    if constexpr (K == 1)
    {
        const auto* bits = reinterpret_cast<const uint32_t*>(temp_edges);
        int offset = ri * (edges / 32) + (e / 64) * 2 + (e & 1);
        return (bits[offset] >> ((e / 2) & 31)) & 1;
    }
    else if constexpr (K == 2)
    {
        size_t idx = (size_t) edges * (size_t) ri + (size_t) e;
        return (temp_edges[idx >> 2] >> ((e & 3) * 2)) & 3;
    }
    else if constexpr (K == 3 || K == 4)
    {
        uint8_t pb = temp_edges[((size_t) edges * (size_t) ri + (size_t) e) >> 1];
        return (e & 1) ? (pb >> 4) : (pb & 0x0f);
    }
    else
    {
        return (int) temp_edges[(size_t) edges * (size_t) ri + (size_t) e];
    }
}

struct Fp32FalseTag { static constexpr bool value = false; };
struct Fp32TrueTag  { static constexpr bool value = true; };

template <int K, int LT = 256>
__device__ void quantize_tiles_fp32_exact_impl
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    float* __restrict__ temp_costs_ptr,
    uint8_t* __restrict__ temp_edges_ptr,
    const half2* __restrict__ lut,
    const int tile_len
)
{
    static_assert(K >= 1 && K <= 6 && LT % 2 == 0, "Invalid K or LT");
    const int L = LT ? LT : tile_len;
    __builtin_assume(L >= 16);
    const int half_L = L >> 1;
    constexpr int NT = fp32_num_threads(K);
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    constexpr int EPB = fp32_edges_per_byte(K);
    const int history_bytes = L * (edges / EPB);
    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + (int64_t) L * tile_idx;
    float* output_tile = output_tiles_ptr + (int64_t) L * tile_idx;
    uint16_t* output_indices = output_indices_ptr + (int64_t) L * tile_idx;
    uint8_t* temp_edges = temp_edges_ptr + (int64_t) history_bytes * tile_idx;
    const half* lut_h = reinterpret_cast<const half*>(lut);

    extern __shared__ uint8_t shbuf[];
    float* sh_input_tile = reinterpret_cast<float*>(shbuf);
    float* sh_red_c = reinterpret_cast<float*>(shbuf + L * sizeof(float));
    int* sh_red_s = reinterpret_cast<int*>(sh_red_c + 32);
    float* sh_costs = reinterpret_cast<float*>(sh_red_s + 32);

    // K=1: global ping-pong FP32 cost buffer (2 * edges * sizeof(float) = 256 KiB/tile)
    // K=2: single SMEM FP32 cost buffer (edges * sizeof(float) = 64 KiB) + register staging
    // K=3..6: ping-pong SMEM FP32 cost buffers (2 * edges * sizeof(float) <= 64 KiB)
    float* cost_a = (K == 1) ? (temp_costs_ptr + (size_t) 2 * edges * tile_idx) : sh_costs;

    for (int i = thread; i < L; i += NT)
        sh_input_tile[i] = input_tile[i];
    __syncthreads();

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto argmin_cost_exact = [&](const float* final_costs, int ri_last) -> int
    {
        float best_c = F_INF;
        int best_s = 0x7fffffff;
        for (int e = thread; e < edges; e += NT)
        {
            float c = final_costs[e];
            int h = read_hist_branch<K, edges>(temp_edges, ri_last, e);
            int s = (h << Kr) | e;
            fp32_reduce_min_state(best_c, best_s, c, s);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float oc = __shfl_xor_sync(0xffffffffu, best_c, offset);
            int os = __shfl_xor_sync(0xffffffffu, best_s, offset);
            fp32_reduce_min_state(best_c, best_s, oc, os);
        }
        if ((thread & 31) == 0)
        {
            sh_red_c[thread >> 5] = best_c;
            sh_red_s[thread >> 5] = best_s;
        }
        __syncthreads();
        if (thread < 32)
        {
            best_c = (thread < NW) ? sh_red_c[thread] : F_INF;
            best_s = (thread < NW) ? sh_red_s[thread] : 0x7fffffff;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                float oc = __shfl_xor_sync(0xffffffffu, best_c, offset);
                int os = __shfl_xor_sync(0xffffffffu, best_s, offset);
                fp32_reduce_min_state(best_c, best_s, oc, os);
            }
            if (thread == 0)
            {
                sh_red_s[0] = (best_s == 0x7fffffff) ? 0 : (best_s & (edges - 1));
            }
        }
        __syncthreads();
        return sh_red_s[0];
    };

    auto backward = [&](int roll, bool write, int edge) -> int
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                int branch = read_hist_branch<K, edges>(temp_edges, ri, edge);
                const int prev_edge = ((branch & (max_q - 1)) << (16 - 2 * K)) | (edge >> K);
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (uint16_t) encoded;
                    output_tile[ri] = __half2float(__ldg(lut_h + encoded));
                }
                else if (ri == 0)
                {
                    break;
                }
            }
        }
        if (thread == 0) sh_red_s[0] = edge;
        __syncthreads();
        return sh_red_s[0];
    };

    if constexpr (K == 2 && LT != 0)
    {
        constexpr int NT_ = NT;
        constexpr int NP = edges / (2 * NT_);
        constexpr int NC = max_q;
        constexpr int PRED_STRIDE = 1 << (16 - 2 * K);
        const uint32_t* lut_u32 = reinterpret_cast<const uint32_t*>(lut);

        constexpr bool PRELOAD_LUT = true;
        uint32_t values[PRELOAD_LUT ? NP : 1][PRELOAD_LUT ? NC : 1];
        if constexpr (PRELOAD_LUT)
        {
            #pragma unroll
            for (int j = 0; j < NP; ++j)
            {
                int out = 2 * (thread + j * NT_);
                #pragma unroll
                for (int c = 0; c < NC; ++c)
                {
                    int state = (c << Kr) | out;
                    values[j][c] = __ldg(&lut_u32[state >> 1]);
                }
            }
        }

        float next_c0[NP];
        float next_c1[NP];

        auto emit_hist_k2 = [&](int ri, int out, int b0, int b1)
        {
            uint32_t w_pack = (uint32_t) (b0 | (b1 << 2));
            w_pack |= __shfl_down_sync(0xffffffffu, w_pack, 1) << 4;
            w_pack |= __shfl_down_sync(0xffffffffu, w_pack, 2) << 8;
            w_pack |= __shfl_down_sync(0xffffffffu, w_pack, 4) << 16;
            if ((thread & 7) == 0)
                reinterpret_cast<uint32_t*>(temp_edges)[((uint32_t) edges * (uint32_t) ri + (uint32_t) out) >> 4] = w_pack;
        };

        auto step_i0_pass1 = [&](int ri)
        {
            const float w = sh_input_tile[ri];
            #pragma unroll
            for (int j = 0; j < NP; ++j)
            {
                int out = 2 * (thread + j * NT_);
                float2 v2_0 = __half22float2(__ldg(lut + (((0 << Kr) | out) >> 1)));
                float d0 = __fsub_rn(w, v2_0.x);
                float d1 = __fsub_rn(w, v2_0.y);
                float best0 = __fmul_rn(d0, d0);
                float best1 = __fmul_rn(d1, d1);
                #pragma unroll
                for (int c = 1; c < NC; ++c)
                {
                    float2 v2 = __half22float2(__ldg(lut + (((c << Kr) | out) >> 1)));
                    float dx = __fsub_rn(w, v2.x);
                    float dy = __fsub_rn(w, v2.y);
                    float e0 = __fmul_rn(dx, dx);
                    float e1 = __fmul_rn(dy, dy);
                    if (e0 < best0) best0 = e0;
                    if (e1 < best1) best1 = e1;
                }
                reinterpret_cast<float2*>(cost_a)[out >> 1] = make_float2(best0, best1);
            }
            __syncthreads();
        };

        auto step_i0_pass2 = [&](int pre_state)
        {
            const float w = sh_input_tile[0];
            #pragma unroll
            for (int j = 0; j < NP; ++j)
            {
                int out = 2 * (thread + j * NT_);
                float best0 = F_INF, best1 = F_INF;
                int b0 = 0, b1 = 0;
                #pragma unroll
                for (int c = 0; c < NC; ++c)
                {
                    int state = (c << Kr) | out;
                    int pred = state >> K;
                    float2 v2 = __half22float2(__ldg(lut + (state >> 1)));
                    float d0 = __fsub_rn(w, v2.x);
                    float d1 = __fsub_rn(w, v2.y);
                    float e0 = __fmul_rn(d0, d0);
                    float e1 = __fmul_rn(d1, d1);
                    if (pred != pre_state)
                    {
                        e0 = F_INF;
                        e1 = F_INF;
                    }
                    if (e0 < best0) { best0 = e0; b0 = c; }
                    if (e1 < best1) { best1 = e1; b1 = c; }
                }
                reinterpret_cast<float2*>(cost_a)[out >> 1] = make_float2(best0, best1);
                emit_hist_k2(0, out, b0, b1);
            }
            __syncthreads();
        };

        auto run_steps_k2 = [&](int i_start, int i_end, int ri_offset, auto write_hist_tag)
        {
            constexpr bool WRITE_HIST = decltype(write_hist_tag)::value;
            for (int i = i_start; i < i_end; ++i)
            {
                const int ri = i + ri_offset;
                const float w = sh_input_tile[ri];
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT_);
                    const float* prv_j = cost_a + (out >> K);

                    float2 v2_0;
                    if constexpr (PRELOAD_LUT)
                        v2_0 = unpack_h2_in_loop(values[j][0], i);
                    else
                        v2_0 = __half22float2(__ldg(lut + (((0 << Kr) | out) >> 1)));
                    float d0 = __fsub_rn(w, v2_0.x);
                    float d1 = __fsub_rn(w, v2_0.y);
                    float e0 = __fmul_rn(d0, d0);
                    float e1 = __fmul_rn(d1, d1);
                    float p0 = prv_j[0];
                    float best0 = __fadd_rn(e0, p0);
                    float best1 = __fadd_rn(e1, p0);
                    int b0 = 0, b1 = 0;

                    #pragma unroll
                    for (int c = 1; c < NC; ++c)
                    {
                        float2 v2;
                        if constexpr (PRELOAD_LUT)
                            v2 = unpack_h2_in_loop(values[j][c], i);
                        else
                            v2 = __half22float2(__ldg(lut + (((c << Kr) | out) >> 1)));
                        float dx = __fsub_rn(w, v2.x);
                        float dy = __fsub_rn(w, v2.y);
                        float ex = __fmul_rn(dx, dx);
                        float ey = __fmul_rn(dy, dy);
                        float p = prv_j[c * PRED_STRIDE];
                        ex = __fadd_rn(ex, p);
                        ey = __fadd_rn(ey, p);
                        if (ex < best0) { best0 = ex; if constexpr (WRITE_HIST) b0 = c; }
                        if (ey < best1) { best1 = ey; if constexpr (WRITE_HIST) b1 = c; }
                    }
                    next_c0[j] = best0;
                    next_c1[j] = best1;
                    if constexpr (WRITE_HIST)
                        emit_hist_k2(ri, out, b0, b1);
                }
                __syncthreads();
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT_);
                    reinterpret_cast<float2*>(cost_a)[out >> 1] = make_float2(next_c0[j], next_c1[j]);
                }
                __syncthreads();
            }
        };

        // Pass 1 (roll = half_L)
        step_i0_pass1(half_L);
        run_steps_k2(1, half_L, half_L, Fp32FalseTag{});
        run_steps_k2(half_L, L, -half_L, Fp32TrueTag{});
        int init_hi = argmin_cost_exact(cost_a, half_L - 1);
        int end_state = backward(half_L, false, init_hi);

        // Pass 2 (roll = 0, pre_state = end_state)
        step_i0_pass2(end_state);
        run_steps_k2(1, L, 0, Fp32TrueTag{});
        backward(0, true, end_state);
    }
    else if constexpr (K == 2) // LT == 0 (row_k2): zero-spill __ldg + 2-bit packed history + STS.64
    {
        constexpr int NT_ = NT;
        constexpr int NP = edges / (2 * NT_);
        constexpr int NC = max_q;
        float next_c0[NP];
        float next_c1[NP];

        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                const int ri = ring(i, roll);
                const float w = sh_input_tile[ri];
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT_);
                    float best0 = F_INF, best1 = F_INF;
                    int b0 = 0, b1 = 0;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = (c << Kr) | out;
                        int pred = state >> K;
                        float2 v2 = __half22float2(__ldg(lut + (state >> 1)));
                        float d0 = __fsub_rn(w, v2.x);
                        float d1 = __fsub_rn(w, v2.y);
                        float e0 = __fmul_rn(d0, d0);
                        float e1 = __fmul_rn(d1, d1);
                        if (i == 0)
                        {
                            if (pre_state >= 0 && pred != pre_state)
                            {
                                e0 = F_INF;
                                e1 = F_INF;
                            }
                        }
                        else
                        {
                            float p = cost_a[pred];
                            e0 = __fadd_rn(e0, p);
                            e1 = __fadd_rn(e1, p);
                        }
                        if (e0 < best0) { best0 = e0; b0 = c; }
                        if (e1 < best1) { best1 = e1; b1 = c; }
                    }
                    next_c0[j] = best0;
                    next_c1[j] = best1;
                    if (pre_state >= 0 || ri < half_L)
                    {
                        uint32_t w_pack = (uint32_t) (b0 | (b1 << 2));
                        w_pack |= __shfl_down_sync(0xffffffffu, w_pack, 1) << 4;
                        w_pack |= __shfl_down_sync(0xffffffffu, w_pack, 2) << 8;
                        w_pack |= __shfl_down_sync(0xffffffffu, w_pack, 4) << 16;
                        if ((thread & 7) == 0)
                            reinterpret_cast<uint32_t*>(temp_edges)[((uint32_t) edges * (uint32_t) ri + (uint32_t) out) >> 4] = w_pack;
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT_);
                    reinterpret_cast<float2*>(cost_a)[out >> 1] = make_float2(next_c0[j], next_c1[j]);
                }
                __syncthreads();
            }
        };

        forward(half_L, -1);
        int init_hi = argmin_cost_exact(cost_a, half_L - 1);
        int end_state = backward(half_L, false, init_hi);
        forward(0, end_state);
        backward(0, true, end_state);
    }
    else if constexpr (K == 3 || K == 4)
    {
        constexpr int NT_ = NT;
        constexpr int NP = edges / (2 * NT_);
        constexpr int NC = max_q;
        constexpr int PRED_STRIDE = 1 << (16 - 2 * K);
        const uint32_t* lut_u32 = reinterpret_cast<const uint32_t*>(lut);

        constexpr bool PRELOAD_LUT = true;
        uint32_t values[PRELOAD_LUT ? NP : 1][PRELOAD_LUT ? NC : 1];
        if constexpr (PRELOAD_LUT)
        {
            #pragma unroll
            for (int j = 0; j < NP; ++j)
            {
                int out = 2 * (thread + j * NT_);
                #pragma unroll
                for (int c = 0; c < NC; ++c)
                {
                    int state = (c << Kr) | out;
                    values[j][c] = __ldg(&lut_u32[state >> 1]);
                }
            }
        }

        float* cur = cost_a;
        float* prv = cost_a + edges;

        auto step_i0_pass1 = [&](int ri)
        {
            float* tmp = cur; cur = prv; prv = tmp;
            const float w = sh_input_tile[ri];
            #pragma unroll
            for (int j = 0; j < NP; ++j)
            {
                int out = 2 * (thread + j * NT_);
                float2 v2_0 = __half22float2(__ldg(lut + (((0 << Kr) | out) >> 1)));
                float d0 = __fsub_rn(w, v2_0.x);
                float d1 = __fsub_rn(w, v2_0.y);
                float best0 = __fmul_rn(d0, d0);
                float best1 = __fmul_rn(d1, d1);
                #pragma unroll
                for (int c = 1; c < NC; ++c)
                {
                    float2 v2 = __half22float2(__ldg(lut + (((c << Kr) | out) >> 1)));
                    float dx = __fsub_rn(w, v2.x);
                    float dy = __fsub_rn(w, v2.y);
                    float e0 = __fmul_rn(dx, dx);
                    float e1 = __fmul_rn(dy, dy);
                    if (e0 < best0) best0 = e0;
                    if (e1 < best1) best1 = e1;
                }
                reinterpret_cast<float2*>(cur)[out >> 1] = make_float2(best0, best1);
            }
            __syncthreads();
        };

        auto step_i0_pass2 = [&](int pre_state)
        {
            float* tmp = cur; cur = prv; prv = tmp;
            const float w = sh_input_tile[0];
            #pragma unroll
            for (int j = 0; j < NP; ++j)
            {
                int out = 2 * (thread + j * NT_);
                float best0 = F_INF, best1 = F_INF;
                int b0 = 0, b1 = 0;
                #pragma unroll
                for (int c = 0; c < NC; ++c)
                {
                    int state = (c << Kr) | out;
                    int pred = state >> K;
                    float2 v2 = __half22float2(__ldg(lut + (state >> 1)));
                    float d0 = __fsub_rn(w, v2.x);
                    float d1 = __fsub_rn(w, v2.y);
                    float e0 = __fmul_rn(d0, d0);
                    float e1 = __fmul_rn(d1, d1);
                    if (pred != pre_state)
                    {
                        e0 = F_INF;
                        e1 = F_INF;
                    }
                    if (e0 < best0) { best0 = e0; b0 = c; }
                    if (e1 < best1) { best1 = e1; b1 = c; }
                }
                reinterpret_cast<float2*>(cur)[out >> 1] = make_float2(best0, best1);
                temp_edges[out >> 1] = (uint8_t) (b0 | (b1 << 4));
            }
            __syncthreads();
        };

        auto run_steps_k34 = [&](int i_start, int i_end, int ri_offset, auto write_hist_tag)
        {
            constexpr bool WRITE_HIST = decltype(write_hist_tag)::value;
            for (int i = i_start; i < i_end; ++i)
            {
                const int ri = i + ri_offset;
                float* tmp = cur; cur = prv; prv = tmp;
                const float w = sh_input_tile[ri];
                const uint32_t row_off = WRITE_HIST ? ((uint32_t) edges * (uint32_t) ri) : 0u;
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT_);
                    const float* prv_j = prv + (out >> K);

                    float2 v2_0;
                    if constexpr (PRELOAD_LUT)
                        v2_0 = unpack_h2_in_loop(values[j][0], i);
                    else
                        v2_0 = __half22float2(__ldg(lut + (((0 << Kr) | out) >> 1)));
                    float d0 = __fsub_rn(w, v2_0.x);
                    float d1 = __fsub_rn(w, v2_0.y);
                    float e0 = __fmul_rn(d0, d0);
                    float e1 = __fmul_rn(d1, d1);
                    float p0 = prv_j[0];
                    float best0 = __fadd_rn(e0, p0);
                    float best1 = __fadd_rn(e1, p0);
                    int b0 = 0, b1 = 0;

                    #pragma unroll
                    for (int c = 1; c < NC; ++c)
                    {
                        float2 v2;
                        if constexpr (PRELOAD_LUT)
                            v2 = unpack_h2_in_loop(values[j][c], i);
                        else
                            v2 = __half22float2(__ldg(lut + (((c << Kr) | out) >> 1)));
                        float dx = __fsub_rn(w, v2.x);
                        float dy = __fsub_rn(w, v2.y);
                        float ex = __fmul_rn(dx, dx);
                        float ey = __fmul_rn(dy, dy);
                        float p = prv_j[c * PRED_STRIDE];
                        ex = __fadd_rn(ex, p);
                        ey = __fadd_rn(ey, p);
                        if (ex < best0) { best0 = ex; if constexpr (WRITE_HIST) b0 = c; }
                        if (ey < best1) { best1 = ey; if constexpr (WRITE_HIST) b1 = c; }
                    }
                    reinterpret_cast<float2*>(cur)[out >> 1] = make_float2(best0, best1);
                    if constexpr (WRITE_HIST)
                        temp_edges[(row_off + (uint32_t) out) >> 1] = (uint8_t) (b0 | (b1 << 4));
                }
                __syncthreads();
            }
        };

        // Pass 1 (roll = half_L)
        step_i0_pass1(half_L);
        run_steps_k34(1, half_L, half_L, Fp32FalseTag{});
        run_steps_k34(half_L, L, -half_L, Fp32TrueTag{});
        int init_hi = argmin_cost_exact(cur, half_L - 1);
        int end_state = backward(half_L, false, init_hi);

        // Pass 2 (roll = 0, pre_state = end_state)
        step_i0_pass2(end_state);
        run_steps_k34(1, L, 0, Fp32TrueTag{});
        backward(0, true, end_state);
    }
    else if constexpr (K == 5)
    {
        constexpr int NT_ = NT;
        constexpr int NP = edges / (2 * NT_);
        constexpr int NC = max_q;
        float* cur = cost_a;
        float* prv = cost_a + edges;

        auto forward = [&](int roll, int pre_state) -> float*
        {
            for (int i = 0; i < L; ++i)
            {
                const int ri = ring(i, roll);
                float* tmp = cur; cur = prv; prv = tmp;
                const float w = sh_input_tile[ri];
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT_);
                    float best0 = F_INF, best1 = F_INF;
                    int b0 = 0, b1 = 0;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = (c << Kr) | out;
                        int pred = state >> K;
                        float2 v2 = __half22float2(__ldg(lut + (state >> 1)));
                        float d0 = __fsub_rn(w, v2.x);
                        float d1 = __fsub_rn(w, v2.y);
                        float e0 = __fmul_rn(d0, d0);
                        float e1 = __fmul_rn(d1, d1);
                        if (i == 0)
                        {
                            if (pre_state >= 0 && pred != pre_state)
                            {
                                e0 = F_INF;
                                e1 = F_INF;
                            }
                        }
                        else
                        {
                            float p = prv[pred];
                            e0 = __fadd_rn(e0, p);
                            e1 = __fadd_rn(e1, p);
                        }
                        if (e0 < best0) { best0 = e0; b0 = c; }
                        if (e1 < best1) { best1 = e1; b1 = c; }
                    }
                    cur[out] = best0;
                    cur[out + 1] = best1;
                    if (pre_state >= 0 || ri < half_L)
                        reinterpret_cast<uint16_t*>(temp_edges)[((size_t) edges * ri + out) >> 1] =
                            (uint16_t) (b0 | (b1 << 8));
                }
                __syncthreads();
            }
            return cur;
        };

        float* final_c = forward(half_L, -1);
        int init_hi = argmin_cost_exact(final_c, half_L - 1);
        int end_state = backward(half_L, false, init_hi);
        forward(0, end_state);
        backward(0, true, end_state);
    }
    else if constexpr (K == 6)
    {
        float* cur = cost_a;
        float* prv = cost_a + edges;

        auto forward = [&](int roll, int pre_state) -> float*
        {
            for (int i = 0; i < L; ++i)
            {
                const int ri = ring(i, roll);
                float* tmp = cur; cur = prv; prv = tmp;
                const float w = sh_input_tile[ri];
                for (int out = 2 * thread; out < edges; out += 2 * NT)
                {
                    float best0 = F_INF, best1 = F_INF;
                    int b0 = 0, b1 = 0;
                    #pragma unroll
                    for (int c = 0; c < max_q; ++c)
                    {
                        int state = (c << Kr) | out;
                        int pred = state >> K;
                        float2 v2 = __half22float2(__ldg(lut + (state >> 1)));
                        float d0 = __fsub_rn(w, v2.x);
                        float d1 = __fsub_rn(w, v2.y);
                        float e0 = __fmul_rn(d0, d0);
                        float e1 = __fmul_rn(d1, d1);
                        if (i == 0)
                        {
                            if (pre_state >= 0 && pred != pre_state)
                            {
                                e0 = F_INF;
                                e1 = F_INF;
                            }
                        }
                        else
                        {
                            float p = prv[pred];
                            e0 = __fadd_rn(e0, p);
                            e1 = __fadd_rn(e1, p);
                        }
                        if (e0 < best0) { best0 = e0; b0 = c; }
                        if (e1 < best1) { best1 = e1; b1 = c; }
                    }
                    cur[out] = best0;
                    cur[out + 1] = best1;
                    if (pre_state >= 0 || ri < half_L)
                        reinterpret_cast<uint16_t*>(temp_edges)[((size_t) edges * ri + out) >> 1] =
                            (uint16_t) (b0 | (b1 << 8));
                }
                __syncthreads();
            }
            return cur;
        };

        float* final_c = forward(half_L, -1);
        int init_hi = argmin_cost_exact(final_c, half_L - 1);
        int end_state = backward(half_L, false, init_hi);
        forward(0, end_state);
        backward(0, true, end_state);
    }
    else // K == 1 (global ping-pong FP32 cost buffers, 1-bit packed history)
    {
        float* cur = cost_a;
        float* prv = cost_a + edges;

        auto forward = [&](int roll, int pre_state) -> float*
        {
            for (int i = 0; i < L; ++i)
            {
                const int ri = ring(i, roll);
                float* tmp = cur; cur = prv; prv = tmp;
                const float w = sh_input_tile[ri];
                for (int out = 2 * thread; out < edges; out += 2 * NT)
                {
                    float best0 = F_INF, best1 = F_INF;
                    int b0 = 0, b1 = 0;
                    #pragma unroll
                    for (int c = 0; c < max_q; ++c)
                    {
                        int state = (c << Kr) | out;
                        int pred = state >> K;
                        float2 v2 = __half22float2(__ldg(lut + (state >> 1)));
                        float d0 = __fsub_rn(w, v2.x);
                        float d1 = __fsub_rn(w, v2.y);
                        float e0 = __fmul_rn(d0, d0);
                        float e1 = __fmul_rn(d1, d1);
                        if (i == 0)
                        {
                            if (pre_state >= 0 && pred != pre_state)
                            {
                                e0 = F_INF;
                                e1 = F_INF;
                            }
                        }
                        else
                        {
                            float p = prv[pred];
                            e0 = __fadd_rn(e0, p);
                            e1 = __fadd_rn(e1, p);
                        }
                        if (e0 < best0) { best0 = e0; b0 = c; }
                        if (e1 < best1) { best1 = e1; b1 = c; }
                    }
                    cur[out] = best0;
                    cur[out + 1] = best1;
                    if (pre_state >= 0 || ri < half_L)
                    {
                        unsigned a = __ballot_sync(0xffffffffu, b0 & 1);
                        unsigned b = __ballot_sync(0xffffffffu, b1 & 1);
                        if ((thread & 31) == 0)
                        {
                            int offset = ri * (edges / 32) + (out / 64) * 2;
                            reinterpret_cast<uint32_t*>(temp_edges)[offset] = a;
                            reinterpret_cast<uint32_t*>(temp_edges)[offset + 1] = b;
                        }
                    }
                }
                __syncthreads();
            }
            return cur;
        };

        float* final_c = forward(half_L, -1);
        int init_hi = argmin_cost_exact(final_c, half_L - 1);
        int end_state = backward(half_L, false, init_hi);
        forward(0, end_state);
        backward(0, true, end_state);
    }
}

#define DEF_FP32_EXACT(K) \
extern "C" __global__ __launch_bounds__(fp32_num_threads(K), 1) \
void cptc_fp32_exact_k##K( \
    const float* __restrict__ input_tiles_ptr, \
    float* __restrict__ output_tiles_ptr, \
    uint16_t* __restrict__ output_indices_ptr, \
    float* __restrict__ temp_costs_ptr, \
    uint8_t* __restrict__ temp_edges_ptr, \
    const half2* __restrict__ lut, \
    int tile_len) \
{ \
    quantize_tiles_fp32_exact_impl<K, 256>( \
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, temp_costs_ptr, temp_edges_ptr, lut, tile_len); \
}

#define DEF_FP32_EXACT_ROW(K) \
extern "C" __global__ __launch_bounds__(fp32_num_threads(K), 1) \
void cptc_fp32_exact_row_k##K( \
    const float* __restrict__ input_tiles_ptr, \
    float* __restrict__ output_tiles_ptr, \
    uint16_t* __restrict__ output_indices_ptr, \
    float* __restrict__ temp_costs_ptr, \
    uint8_t* __restrict__ temp_edges_ptr, \
    const half2* __restrict__ lut, \
    int tile_len) \
{ \
    quantize_tiles_fp32_exact_impl<K, 0>( \
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, temp_costs_ptr, temp_edges_ptr, lut, tile_len); \
}

DEF_FP32_EXACT(1)
DEF_FP32_EXACT(2)
DEF_FP32_EXACT(3)
DEF_FP32_EXACT(4)
DEF_FP32_EXACT(5)
DEF_FP32_EXACT(6)

DEF_FP32_EXACT_ROW(2)
DEF_FP32_EXACT_ROW(3)
DEF_FP32_EXACT_ROW(4)
