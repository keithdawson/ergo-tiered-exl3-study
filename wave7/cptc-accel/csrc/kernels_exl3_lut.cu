// Study-only fused LUT Viterbi CUDA kernels for offline CPTC acceleration.
// Self-contained: depends only on <cuda_fp16.h>, <stdint.h>, <math.h> (no PyTorch headers).
//
// Attribution:
//   - quantize_tiles_lut_generic_impl and quantize_tiles_lut_optimized_impl are adapted from
//     ExLlamaV3 1.6.8 (MIT License, Copyright (c) 2025 Turboderp):
//       exllamav3_ext/quant/quantize_tiles_kernel.cuh
//       exllamav3_ext/quant/quantize_tiles_optimized.cuh
//     Modified so ALL codebook accesses (step 0, steps 1..L-1, register preload, and backward
//     reconstruction) read exclusively from the caller-supplied 65,536-entry FP16 LUT.
//
//   - cptc_gptq_cached_impl is ported for benchmark comparison from ModelCloud GPTQModel
//     commit adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4, gptqmodel_ext/cptc/cptc_kernels.cu
//     (SPDX-FileCopyrightText: 2026 ModelCloud.ai; SPDX-License-Identifier: Apache-2.0),
//     specifically the non-parity, non-exact Cached=true path of encode_kernel.

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#ifndef H_INF
#define H_INF __ushort_as_half(0x7c00)
#endif
#ifndef F_INF
#define F_INF __int_as_float(0x7f800000)
#endif

#if defined(__CUDA_ARCH__)
#define QT_ARCH __CUDA_ARCH__
#else
#define QT_ARCH 0
#endif

// ---------------------------------------------------------------------------
// Shared helpers (adapted from ExLlamaV3 quantize_tiles_kernel.cuh, MIT)
// ---------------------------------------------------------------------------

__host__ __device__ constexpr int qt_num_threads(int K, int arch)
{
    return (arch < 1000 && K >= 7) ? (32768 >> K) : 512;
}

__host__ __device__ constexpr int qt_min_blocks(int K, int arch)
{
    return K == 6 ? 1 : 1024 / qt_num_threads(K, arch);
}

__host__ __device__ constexpr int qt_optimized_threads(int K)
{
    // Matches ExLlamaV3 sm_120/sm_89 tuning for K=1..6 (mul1 cb=2): NT=512 at K=5,6; NT=1024 at K<=4.
    return (K == 5 || K == 6) ? 512 : 1024;
}

__device__ __forceinline__ uint32_t qt_warp_min(uint32_t value)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffffu, value);
#else
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value = min(value, __shfl_xor_sync(0xffffffffu, value, offset));
    return value;
#endif
}

// ---------------------------------------------------------------------------
// Generic LUT Viterbi kernel (ExLlamaV3 quantize_tiles_kernel.cuh, MIT)
// ---------------------------------------------------------------------------

template <int K, int LT = 256>
__device__ void quantize_tiles_lut_generic_impl
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ temp_costs_ptr,
    uint16_t* __restrict__ temp_edges_ptr,
    const half2* __restrict__ lut,
    const int tile_len
)
{
    static_assert(K >= 1 && K <= 6 && LT % 2 == 0, "Invalid K or LT");
    const int L = LT ? LT : tile_len;
    __builtin_assume(L >= 16);
    extern __shared__ uint8_t shbuf[];
    uint8_t* sh = shbuf;

    constexpr int NT = qt_num_threads(K, QT_ARCH);
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;

    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + (int64_t) L * tile_idx;
    float* output_tile = output_tiles_ptr + (int64_t) L * tile_idx;
    uint16_t* output_indices = output_indices_ptr + (int64_t) L * tile_idx;
    uint16_t* temp_edges = temp_edges_ptr + (size_t) L * edges * tile_idx;
    const half* lut_h = reinterpret_cast<const half*>(lut);

    half* sh_input_tile = (half*) sh; sh += L * sizeof(half);
    sh += 32 * sizeof(half); // preserve sh_min slot layout
    int* sh_idx = (int*) sh; sh += 32 * sizeof(int);

    half* sh_temp_costs = (half*) sh;
    half* temp_costs = K >= 2 ? sh_temp_costs : temp_costs_ptr + (size_t) 2 * edges * tile_idx;
    half* temp_costs_inc = temp_costs + edges;

    for (int i = thread; i < L; i += NT) sh_input_tile[i] = __float2half_rn(input_tile[i]);
    __syncthreads();

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto forward = [&](int roll, int pre_state)
    {
        int ri = ring(0, roll);
        half* t = temp_costs;
        temp_costs = temp_costs_inc;
        temp_costs_inc = t;

        for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
        {
            const half2 w2 = __half2half2(sh_input_tile[ri]);
            int in_edge_idx = out_edge_idx >> K;
            half2 decoded2 = __ldg(lut + (out_edge_idx >> 1));
            half2 dh2 = __hsub2(decoded2, w2);
            half2 min_err2 = __hmul2(dh2, dh2);
            if (pre_state >= 0 && in_edge_idx != pre_state) min_err2 = __half2half2(H_INF);
            int min_in_edge0 = in_edge_idx;
            int min_in_edge1 = in_edge_idx;

            #pragma unroll
            for (int k = 1; k < max_q; ++k)
            {
                const int state0 = (k << Kr) | out_edge_idx;
                in_edge_idx = state0 >> K;
                decoded2 = __ldg(lut + (state0 >> 1));
                dh2 = __hsub2(decoded2, w2);
                half2 err2 = __hmul2(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state) err2 = __half2half2(H_INF);
                if (__hlt(__low2half(err2), __low2half(min_err2)))
                {
                    min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                    min_in_edge0 = in_edge_idx;
                }
                if (__hlt(__high2half(err2), __high2half(min_err2)))
                {
                    min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                    min_in_edge1 = in_edge_idx;
                }
            }

            reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
            if (pre_state >= 0 || ri < L / 2)
            {
                temp_edges[edges * ri + out_edge_idx] = (uint16_t) min_in_edge0;
                temp_edges[edges * ri + out_edge_idx + 1] = (uint16_t) min_in_edge1;
            }
        }
        __syncthreads();

        for (int i = 1; i < L; ++i)
        {
            ri = ring(i, roll);
            t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;

            for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
            {
                const half2 w2 = __half2half2(sh_input_tile[ri]);
                int in_edge_idx = out_edge_idx >> K;
                half2 decoded2 = __ldg(lut + (out_edge_idx >> 1));
                half2 dh2 = __hsub2(decoded2, w2);
                half2 min_err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                int min_in_edge0 = in_edge_idx;
                int min_in_edge1 = in_edge_idx;

                #pragma unroll
                for (int k = 1; k < max_q; ++k)
                {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    decoded2 = __ldg(lut + (state0 >> 1));
                    dh2 = __hsub2(decoded2, w2);
                    half2 err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                    if (__hlt(__low2half(err2), __low2half(min_err2)))
                    {
                        min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                        min_in_edge0 = in_edge_idx;
                    }
                    if (__hlt(__high2half(err2), __high2half(min_err2)))
                    {
                        min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                        min_in_edge1 = in_edge_idx;
                    }
                }

                reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                if (pre_state >= 0 || ri < L / 2)
                {
                    temp_edges[edges * ri + out_edge_idx] = (uint16_t) min_in_edge0;
                    temp_edges[edges * ri + out_edge_idx + 1] = (uint16_t) min_in_edge1;
                }
            }
            __syncthreads();
        }
    };

    auto argmin_cost = [&]()
    {
        uint32_t best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT)
        {
            unsigned v = e & 1023;
            unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
            unsigned key = ((uint32_t) __half_as_ushort(temp_costs[e]) << 16) | rank;
            best = min(best, key);
        }
        best = qt_warp_min(best);
        if ((thread & 31) == 0)
            ((uint32_t*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((uint32_t*) sh_idx)[thread] : 0x7c00ffffu;
            best = qt_warp_min(best);
        }
        unsigned rank = best & 65535;
        unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                const int prev_edge = (int) temp_edges[edges * ri + edge];
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (uint16_t) encoded;
                    output_tile[ri] = __half2float(__ldg(lut_h + encoded));
                }
                else if (ri == 0) break;
            }
        }
        if (thread == 0) sh_idx[0] = edge;
        __syncthreads();
        return sh_idx[0];
    };

    forward(L / 2, -1);
    int end_state = backward(L / 2, false, argmin_cost());
    forward(0, end_state);
    backward(0, true, end_state);
}

// ---------------------------------------------------------------------------
// Optimized LUT Viterbi kernel (ExLlamaV3 quantize_tiles_optimized.cuh, MIT)
// ---------------------------------------------------------------------------

template <int K, int LT = 256>
__device__ void quantize_tiles_lut_optimized_impl
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ /*temp_costs_ptr*/,
    uint8_t* __restrict__ temp_edges_ptr,
    const half2* __restrict__ lut,
    const int tile_len
)
{
    static_assert(K >= 1 && K <= 6 && LT % 2 == 0, "Invalid K or LT");
    const int L = LT ? LT : tile_len;
    __builtin_assume(L >= 16);
    constexpr int NT = qt_optimized_threads(K);
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    const int history_bytes = L * edges / (K == 1 ? 8 : 1);
    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + (int64_t) L * tile_idx;
    float* output_tile = output_tiles_ptr + (int64_t) L * tile_idx;
    uint16_t* output_indices = output_indices_ptr + (int64_t) L * tile_idx;
    uint8_t* temp_edges = temp_edges_ptr + (int64_t) history_bytes * tile_idx;
    const half* lut_h = reinterpret_cast<const half*>(lut);

    extern __shared__ uint8_t shbuf[];
    half* sh_input_tile = reinterpret_cast<half*>(shbuf);
    int* sh_idx = reinterpret_cast<int*>(shbuf + L * sizeof(half) + 64);
    half* temp_costs = reinterpret_cast<half*>(shbuf + L * sizeof(half) + 64 + 128);
    for (int i = thread; i < L; i += NT)
        sh_input_tile[i] = __float2half_rn(input_tile[i]);
    __syncthreads();

    half* temp_costs_inc = temp_costs + (K == 1 ? 0 : edges);

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto argmin_cost = [&]()
    {
        uint32_t best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT)
        {
            unsigned v = e & 1023;
            unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
            unsigned key = ((uint32_t) __half_as_ushort(temp_costs[e]) << 16) | rank;
            best = min(best, key);
        }
        best = qt_warp_min(best);
        if ((thread & 31) == 0)
            ((uint32_t*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((uint32_t*) sh_idx)[thread] : 0x7c00ffffu;
            best = qt_warp_min(best);
        }
        unsigned rank = best & 65535;
        unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                int branch;
                if constexpr (K == 1)
                {
                    const auto* bits = reinterpret_cast<const uint32_t*>(temp_edges);
                    int offset = ri * (edges / 32) + (edge / 64) * 2 + (edge & 1);
                    branch = (bits[offset] >> ((edge / 2) & 31)) & 1;
                }
                else
                {
                    branch = temp_edges[edges * ri + edge];
                }
                const int prev_edge = ((branch & (max_q - 1)) << (16 - 2 * K)) | (edge >> K);
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (uint16_t) encoded;
                    output_tile[ri] = __half2float(__ldg(lut_h + encoded));
                }
                else if (ri == 0)
                    break;
            }
        }
        if (thread == 0) sh_idx[0] = edge;
        __syncthreads();
        return sh_idx[0];
    };

    auto solve = [&](auto& forward)
    {
        forward(L / 2, -1);
        int end_state = backward(L / 2, false, argmin_cost());
        forward(0, end_state);
        backward(0, true, end_state);
    };

    if constexpr (K == 1)
    {
        constexpr int NP = edges / (2 * NT);
        constexpr int NC = max_q;
        half2 next_cost[NP];
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                half2 w = __half2half2(sh_input_tile[ri]);

                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT);
                    half2 best = __half2half2(H_INF);
                    int b0 = 0x7fffffff, b1 = 0x7fffffff;

                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = (c << Kr) | out;
                        int pred = state >> K;
                        half2 d = __hsub2(__ldg(lut + (state >> 1)), w);
                        half2 err;
                        if (i == 0)
                        {
                            err = __hmul2(d, d);
                            if (pre_state >= 0 && pred != pre_state)
                                err = __half2half2(H_INF);
                        }
                        else
                            err = __hfma2(d, d, __half2half2(temp_costs_inc[pred]));
                        if (c == 0 || __hlt(__low2half(err), __low2half(best)))
                        {
                            best = __halves2half2(__low2half(err), __high2half(best));
                            b0 = pred;
                        }
                        if (c == 0 || __hlt(__high2half(err), __high2half(best)))
                        {
                            best = __halves2half2(__low2half(best), __high2half(err));
                            b1 = pred;
                        }
                    }

                    next_cost[j] = best;
                    if (pre_state >= 0 || ri < L / 2)
                    {
                        unsigned a = __ballot_sync(0xffffffffu, (b0 >> (16 - 2 * K)) & 1);
                        unsigned b = __ballot_sync(0xffffffffu, (b1 >> (16 - 2 * K)) & 1);
                        if ((thread & 31) == 0)
                        {
                            int offset = ri * (edges / 32) + (out / 64) * 2;
                            reinterpret_cast<uint32_t*>(temp_edges)[offset] = a;
                            reinterpret_cast<uint32_t*>(temp_edges)[offset + 1] = b;
                        }
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT);
                    reinterpret_cast<half2*>(temp_costs)[out / 2] = next_cost[j];
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    else if constexpr (K <= 3)
    {
        // Note: on sm_89 NT=1024 caps registers at 64/thread. Loading the 128 KiB L1/L2-resident
        // LUT via __ldg eliminates the 16B/56B local-memory spills seen when preloading values[NP][NC]
        // while keeping the optimized byte-history layout (2x smaller temp_edges than generic).
        constexpr int NP = edges / (2 * NT);
        constexpr int NC = max_q;
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                half2 w = __half2half2(sh_input_tile[ri]);
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT);
                    half2 best = __half2half2(H_INF);
                    int b0 = 0x7fffffff, b1 = 0x7fffffff;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = (c << Kr) | out;
                        int pred = state >> K;
                        half2 d = __hsub2(__ldg(lut + (state >> 1)), w);
                        half2 err;
                        if (i == 0)
                        {
                            err = __hmul2(d, d);
                            if (pre_state >= 0 && pred != pre_state)
                                err = __half2half2(H_INF);
                        }
                        else
                            err = __hfma2(d, d, __half2half2(temp_costs_inc[pred]));
                        if (c == 0 || __hlt(__low2half(err), __low2half(best)))
                        {
                            best = __halves2half2(__low2half(err), __high2half(best));
                            b0 = pred;
                        }
                        if (c == 0 || __hlt(__high2half(err), __high2half(best)))
                        {
                            best = __halves2half2(__low2half(best), __high2half(err));
                            b1 = pred;
                        }
                    }

                    reinterpret_cast<half2*>(temp_costs)[out / 2] = best;
                    if (pre_state >= 0 || ri < L / 2)
                    {
                        ((uint16_t*) temp_edges)[(edges * ri + out) / 2] =
                            ((b0 >> (16 - 2 * K)) & 255) | (((b1 >> (16 - 2 * K)) & 255) << 8);
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    else if constexpr (K <= 5)
    {
        constexpr int NP = edges / (2 * NT);
        constexpr int NC = max_q;
        half2 values[NP][NC];
        #pragma unroll
        for (int j = 0; j < NP; ++j)
        {
            int out = 2 * (thread + j * NT);
            #pragma unroll
            for (int c = 0; c < NC; ++c)
            {
                int state = (c << Kr) | out;
                values[j][c] = __ldg(lut + (state >> 1));
            }
        }
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                half2 w = __half2half2(sh_input_tile[ri]);
                #pragma unroll
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread + j * NT);
                    uint32_t best0 = 0x7c00ffffu, best1 = 0x7c00ffffu;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = (c << Kr) | out;
                        int pred = state >> K;
                        half2 d = __hsub2(values[j][c], w);
                        half2 err;
                        if (i == 0)
                        {
                            err = __hmul2(d, d);
                            if (pre_state >= 0 && pred != pre_state)
                                err = __half2half2(H_INF);
                        }
                        else
                            err = __hfma2(d, d, __half2half2(temp_costs_inc[pred]));

                        best0 = min(best0, ((uint32_t) __half_as_ushort(__low2half(err)) << 16) | pred);
                        best1 = min(best1, ((uint32_t) __half_as_ushort(__high2half(err)) << 16) | pred);
                    }

                    half2 best = __halves2half2(__ushort_as_half(best0 >> 16), __ushort_as_half(best1 >> 16));
                    int b0 = best0 & 65535, b1 = best1 & 65535;
                    reinterpret_cast<half2*>(temp_costs)[out / 2] = best;
                    if (pre_state >= 0 || ri < L / 2)
                    {
                        ((uint16_t*) temp_edges)[(edges * ri + out) / 2] =
                            ((b0 >> (16 - 2 * K)) & 255) | (((b1 >> (16 - 2 * K)) & 255) << 8);
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    else // K == 6
    {
        auto forward = [&](int roll, int pre_state)
        {
            int ri = ring(0, roll);
            half* t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;

            for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
            {
                const half2 w2 = __half2half2(sh_input_tile[ri]);
                int in_edge_idx = out_edge_idx >> K;
                half2 decoded2 = __ldg(lut + (out_edge_idx >> 1));
                half2 dh2 = __hsub2(decoded2, w2);
                half2 min_err2 = __hmul2(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state)
                    min_err2 = __half2half2(H_INF);
                uint32_t best0 = ((uint32_t) __half_as_ushort(__low2half(min_err2)) << 16) | in_edge_idx;
                uint32_t best1 = ((uint32_t) __half_as_ushort(__high2half(min_err2)) << 16) | in_edge_idx;

                #pragma unroll
                for (int k = 1; k < max_q; ++k)
                {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    decoded2 = __ldg(lut + (state0 >> 1));
                    dh2 = __hsub2(decoded2, w2);
                    half2 err2 = __hmul2(dh2, dh2);
                    if (pre_state >= 0 && in_edge_idx != pre_state)
                        err2 = __half2half2(H_INF);
                    best0 = min(best0, ((uint32_t) __half_as_ushort(__low2half(err2)) << 16) | in_edge_idx);
                    best1 = min(best1, ((uint32_t) __half_as_ushort(__high2half(err2)) << 16) | in_edge_idx);
                }

                min_err2 = __halves2half2(__ushort_as_half(best0 >> 16), __ushort_as_half(best1 >> 16));
                int min_in_edge0 = best0 & 65535;
                int min_in_edge1 = best1 & 65535;
                reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                if (pre_state >= 0 || ri < L / 2)
                {
                    ((uint16_t*) temp_edges)[(edges * ri + out_edge_idx) / 2] =
                        ((min_in_edge0 >> (16 - 2 * K)) & 255) |
                        (((min_in_edge1 >> (16 - 2 * K)) & 255) << 8);
                }
            }
            __syncthreads();

            for (int i = 1; i < L; ++i)
            {
                ri = ring(i, roll);
                t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;

                for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
                {
                    const half2 w2 = __half2half2(sh_input_tile[ri]);
                    int in_edge_idx = out_edge_idx >> K;
                    half2 decoded2 = __ldg(lut + (out_edge_idx >> 1));
                    half2 dh2 = __hsub2(decoded2, w2);
                    half2 min_err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                    uint32_t best0 = ((uint32_t) __half_as_ushort(__low2half(min_err2)) << 16) | in_edge_idx;
                    uint32_t best1 = ((uint32_t) __half_as_ushort(__high2half(min_err2)) << 16) | in_edge_idx;

                    #pragma unroll
                    for (int k = 1; k < max_q; ++k)
                    {
                        const int state0 = (k << Kr) | out_edge_idx;
                        in_edge_idx = state0 >> K;
                        decoded2 = __ldg(lut + (state0 >> 1));
                        dh2 = __hsub2(decoded2, w2);
                        half2 err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                        best0 = min(best0, ((uint32_t) __half_as_ushort(__low2half(err2)) << 16) | in_edge_idx);
                        best1 = min(best1, ((uint32_t) __half_as_ushort(__high2half(err2)) << 16) | in_edge_idx);
                    }

                    min_err2 = __halves2half2(__ushort_as_half(best0 >> 16), __ushort_as_half(best1 >> 16));
                    int min_in_edge0 = best0 & 65535;
                    int min_in_edge1 = best1 & 65535;
                    reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                    if (pre_state >= 0 || ri < L / 2)
                    {
                        ((uint16_t*) temp_edges)[(edges * ri + out_edge_idx) / 2] =
                            ((min_in_edge0 >> (16 - 2 * K)) & 255) |
                            (((min_in_edge1 >> (16 - 2 * K)) & 255) << 8);
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
}

// ---------------------------------------------------------------------------
// GPTQModel native CPTC Cached Viterbi kernel (Apache-2.0, ModelCloud.ai)
// Source: ModelCloud/GPTQModel@adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4
//         gptqmodel_ext/cptc/cptc_kernels.cu, encode_kernel<Bits, true, false, false>
// ---------------------------------------------------------------------------

__device__ __forceinline__ void gptq_select_min(float other, int other_index, float& best, int& index)
{
    if (other < best || (other == best && other_index < index))
    {
        best = other;
        index = other_index;
    }
}

constexpr int kGptqCachedThreads = 512;

template <int Bits>
__device__ void cptc_gptq_cached_impl(
    const float* __restrict__ input,
    const uint32_t* __restrict__ codes,
    int32_t* __restrict__ path,
    uint8_t* __restrict__ back,
    float* __restrict__ global_cost,
    int length
)
{
    constexpr int choices = 1 << Bits;
    constexpr int threads = kGptqCachedThreads;
    constexpr int prefixes = 1 << (16 - Bits);
    constexpr int prefixes_per_thread = prefixes / kGptqCachedThreads;
    constexpr int cols = prefixes / choices;
    const int mask = prefixes - 1;

    input += int64_t(blockIdx.x) * length;
    path += int64_t(blockIdx.x) * length;
    back += int64_t(blockIdx.x) * length * prefixes;

    extern __shared__ float local_cost[];
    const int cost_stride = prefixes + choices;
    float* costs = global_cost ? global_cost + int64_t(blockIdx.x) * 2 * cost_stride : local_cost;

    __shared__ int overlap;
    __shared__ float end_cost[threads];
    __shared__ int end_index[threads];

    auto cost_index = [](int p)
    {
        return (p & (choices - 1)) * (cols + 1) + (p >> Bits);
    };

    uint32_t values[prefixes_per_thread][choices / 2];
    #pragma unroll
    for (int j = 0; j < prefixes_per_thread; ++j)
    {
        const int p = threadIdx.x + j * threads;
        #pragma unroll
        for (int u = 0; u < choices / 2; ++u)
            values[j][u] = codes[u * prefixes + p];
    }

    for (int pass = 0; pass < 2; ++pass)
    {
        const int first = pass == 0 ? length / 2 : 0;
        const int pinned = pass ? overlap : -1;
        for (int t = 0; t < length; ++t)
        {
            const float target = input[t ^ first];
            const float* prev = costs + ((t + 1) & 1) * cost_stride;
            float* curr = costs + (t & 1) * cost_stride;
            #pragma unroll
            for (int j = 0; j < prefixes_per_thread; ++j)
            {
                const int p = threadIdx.x + j * threads;
                const int previous_col = p & (cols - 1);
                float best = F_INF;
                int selected = 0;
                #pragma unroll
                for (int u = 0; u < choices; ++u)
                {
                    const uint32_t code = values[j][u / 2] >> (16 * (u & 1));
                    const float diff = target - __half2float(__ushort_as_half(uint16_t(code)));
                    const float error = diff * diff;
                    float score = error;
                    if (t != 0)
                        score += prev[u * (cols + 1) + previous_col];
                    else if (pass && pinned != (((p << Bits) | u) & mask))
                        score = F_INF;
                    if (score < best)
                    {
                        best = score;
                        selected = u;
                    }
                }
                curr[cost_index(p)] = best;
                if (t >= first) back[int64_t(t) * prefixes + p] = uint8_t(selected);
            }
            __syncthreads();
        }
        if (pass == 0)
        {
            const float* final_costs = costs + ((length - 1) & 1) * cost_stride;
            float best = F_INF;
            int index = prefixes;
            for (int p = threadIdx.x; p < prefixes; p += threads)
                gptq_select_min(final_costs[cost_index(p)], p, best, index);
            end_cost[threadIdx.x] = best;
            end_index[threadIdx.x] = index;
            __syncthreads();
            for (int stride = threads / 2; stride > 0; stride /= 2)
            {
                if (threadIdx.x < stride)
                {
                    gptq_select_min(end_cost[threadIdx.x + stride], end_index[threadIdx.x + stride],
                                    end_cost[threadIdx.x], end_index[threadIdx.x]);
                }
                __syncthreads();
            }
        }
        if (threadIdx.x == 0)
        {
            int prefix = pass == 0 ? end_index[0] : pinned;
            int state = 0;
            for (int t = length - 1; t >= first; --t)
            {
                const int selection = back[int64_t(t) * prefixes + prefix];
                state = (prefix << Bits) | selection;
                prefix = state & mask;
                if (pass) path[t] = state;
            }
            if (pass == 0) overlap = prefix;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Explicit extern "C" kernel entry points for Driver API dispatch
// ---------------------------------------------------------------------------

#define DEF_EXL3_OPT(K) \
extern "C" __global__ __launch_bounds__(qt_optimized_threads(K), 1) \
void cptc_exl3_opt_k##K( \
    const float* __restrict__ input_tiles_ptr, \
    float* __restrict__ output_tiles_ptr, \
    uint16_t* __restrict__ output_indices_ptr, \
    half* __restrict__ temp_costs_ptr, \
    uint8_t* __restrict__ temp_edges_ptr, \
    const half2* __restrict__ lut, \
    int tile_len) \
{ \
    quantize_tiles_lut_optimized_impl<K, 256>( \
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, temp_costs_ptr, temp_edges_ptr, lut, tile_len); \
}

#define DEF_EXL3_OPT_ROW(K) \
extern "C" __global__ __launch_bounds__(qt_optimized_threads(K), 1) \
void cptc_exl3_opt_row_k##K( \
    const float* __restrict__ input_tiles_ptr, \
    float* __restrict__ output_tiles_ptr, \
    uint16_t* __restrict__ output_indices_ptr, \
    half* __restrict__ temp_costs_ptr, \
    uint8_t* __restrict__ temp_edges_ptr, \
    const half2* __restrict__ lut, \
    int tile_len) \
{ \
    quantize_tiles_lut_optimized_impl<K, 0>( \
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, temp_costs_ptr, temp_edges_ptr, lut, tile_len); \
}

#define DEF_EXL3_GEN(K) \
extern "C" __global__ __launch_bounds__(qt_num_threads(K, QT_ARCH), qt_min_blocks(K, QT_ARCH)) \
void cptc_exl3_gen_k##K( \
    const float* __restrict__ input_tiles_ptr, \
    float* __restrict__ output_tiles_ptr, \
    uint16_t* __restrict__ output_indices_ptr, \
    half* __restrict__ temp_costs_ptr, \
    uint16_t* __restrict__ temp_edges_ptr, \
    const half2* __restrict__ lut, \
    int tile_len) \
{ \
    quantize_tiles_lut_generic_impl<K, 256>( \
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, temp_costs_ptr, temp_edges_ptr, lut, tile_len); \
}

#define DEF_EXL3_GEN_ROW(K) \
extern "C" __global__ __launch_bounds__(qt_num_threads(K, QT_ARCH), qt_min_blocks(K, QT_ARCH)) \
void cptc_exl3_gen_row_k##K( \
    const float* __restrict__ input_tiles_ptr, \
    float* __restrict__ output_tiles_ptr, \
    uint16_t* __restrict__ output_indices_ptr, \
    half* __restrict__ temp_costs_ptr, \
    uint16_t* __restrict__ temp_edges_ptr, \
    const half2* __restrict__ lut, \
    int tile_len) \
{ \
    quantize_tiles_lut_generic_impl<K, 0>( \
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr, temp_costs_ptr, temp_edges_ptr, lut, tile_len); \
}

DEF_EXL3_OPT(1)
DEF_EXL3_OPT(2)
DEF_EXL3_OPT(3)
DEF_EXL3_OPT(4)
DEF_EXL3_OPT(5)
DEF_EXL3_OPT(6)

DEF_EXL3_OPT_ROW(2)
DEF_EXL3_OPT_ROW(3)
DEF_EXL3_OPT_ROW(4)

DEF_EXL3_GEN(1)
DEF_EXL3_GEN(2)
DEF_EXL3_GEN(3)
DEF_EXL3_GEN(4)
DEF_EXL3_GEN(5)
DEF_EXL3_GEN(6)

DEF_EXL3_GEN_ROW(2)
DEF_EXL3_GEN_ROW(3)
DEF_EXL3_GEN_ROW(4)

#define DEF_GPTQ_CACHED(K) \
extern "C" __global__ __launch_bounds__(kGptqCachedThreads) \
void cptc_gptq_cached_k##K( \
    const float* __restrict__ input, \
    const uint32_t* __restrict__ codes, \
    int32_t* __restrict__ path, \
    uint8_t* __restrict__ back, \
    float* __restrict__ global_cost, \
    int length) \
{ \
    cptc_gptq_cached_impl<K>(input, codes, path, back, global_cost, length); \
}

DEF_GPTQ_CACHED(2)
DEF_GPTQ_CACHED(3)
DEF_GPTQ_CACHED(4)

extern "C" __global__
void cptc_decode_lut_f32(
    const uint16_t* __restrict__ indices,
    float* __restrict__ out,
    const half* __restrict__ lut,
    int64_t numel)
{
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel)
        out[i] = __half2float(__ldg(lut + indices[i]));
}

extern "C" __global__
void cptc_decode_lut_f16(
    const uint16_t* __restrict__ indices,
    half* __restrict__ out,
    const half* __restrict__ lut,
    int64_t numel)
{
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel)
        out[i] = __ldg(lut + indices[i]);
}
