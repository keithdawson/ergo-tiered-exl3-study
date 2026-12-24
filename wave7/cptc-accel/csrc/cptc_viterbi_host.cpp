// Host pybind11 extension for the isolated Wave 6B CPTC accelerator (runs/cptc-accel/).
//
// Design:
//   - Zero cudart.lib dependency! Compiles with cl.exe linking ONLY PyTorch/Python libs.
//   - Loads nvcuda.dll lazily via LoadLibraryA ONLY when a CUDA operation is actually called
//     (never on module import or during CPU simulator calls).
//   - Loads compiled sm_89+compute_89 fatbins (kernels_exl3_lut.fatbin, kernels_fp32_exact.fatbin)
//     once per CUcontext and caches CUfunction handles and occupancy queries.
//   - Launches kernels via cuLaunchKernel on PyTorch's exact current CUstream.
//   - Every call takes the 65,536-entry LUT explicitly (no global codebook-id cache).
//   - Includes bit-exact C++ CPU simulators for all three backends so full correctness and
//     precision verification can run with CUDA_VISIBLE_DEVICES="".
//
// Attribution:
//   - Driver API loader pattern adapted from ExLlamaV3 1.6.8 exllamav3_ext/cuda_drv.cpp
//     (MIT License, Copyright (c) 2025 Turboderp).
//   - GPTQModel encode_kernel launch geometry matches ModelCloud/GPTQModel
//     adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4 gptqmodel_ext/cptc/cptc_kernels.cu (Apache-2.0).

#include <torch/extension.h>
#include <ATen/ops/empty.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Lazy CUDA Driver API loader (never invoked at import time or on CPU paths)
// ---------------------------------------------------------------------------

#define DRV_STR2(x) #x
#define DRV_STR(x) DRV_STR2(x)

struct CudaDrv {
    decltype(&cuCtxGetCurrent) ctx_get_current = nullptr;
    decltype(&cuCtxGetDevice) ctx_get_device = nullptr;
    decltype(&cuDeviceGetAttribute) device_get_attribute = nullptr;
    decltype(&cuModuleLoadData) module_load_data = nullptr;
    decltype(&cuModuleGetFunction) module_get_function = nullptr;
    decltype(&cuFuncSetAttribute) func_set_attribute = nullptr;
    decltype(&cuFuncGetAttribute) func_get_attribute = nullptr;
    decltype(&cuOccupancyMaxActiveBlocksPerMultiprocessor) occupancy_max_active_blocks = nullptr;
    decltype(&cuLaunchKernel) launch_kernel = nullptr;
    decltype(&cuGetErrorString) get_error_string = nullptr;

    static void* sym(void* lib, const char* name) {
        void* fp = reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
        TORCH_CHECK(fp != nullptr, "cptc_viterbi_ext: CUDA driver symbol not found: ", name);
        return fp;
    }

    static const CudaDrv& instance() {
        static CudaDrv d = []() {
            void* lib = reinterpret_cast<void*>(LoadLibraryA("nvcuda.dll"));
            TORCH_CHECK(lib != nullptr, "cptc_viterbi_ext: could not load nvcuda.dll");
            CudaDrv r{};
            r.ctx_get_current = reinterpret_cast<decltype(&cuCtxGetCurrent)>(sym(lib, DRV_STR(cuCtxGetCurrent)));
            r.ctx_get_device = reinterpret_cast<decltype(&cuCtxGetDevice)>(sym(lib, DRV_STR(cuCtxGetDevice)));
            r.device_get_attribute = reinterpret_cast<decltype(&cuDeviceGetAttribute)>(sym(lib, DRV_STR(cuDeviceGetAttribute)));
            r.module_load_data = reinterpret_cast<decltype(&cuModuleLoadData)>(sym(lib, DRV_STR(cuModuleLoadData)));
            r.module_get_function = reinterpret_cast<decltype(&cuModuleGetFunction)>(sym(lib, DRV_STR(cuModuleGetFunction)));
            r.func_set_attribute = reinterpret_cast<decltype(&cuFuncSetAttribute)>(sym(lib, DRV_STR(cuFuncSetAttribute)));
            r.func_get_attribute = reinterpret_cast<decltype(&cuFuncGetAttribute)>(sym(lib, DRV_STR(cuFuncGetAttribute)));
            r.occupancy_max_active_blocks = reinterpret_cast<decltype(&cuOccupancyMaxActiveBlocksPerMultiprocessor)>(
                sym(lib, DRV_STR(cuOccupancyMaxActiveBlocksPerMultiprocessor)));
            r.launch_kernel = reinterpret_cast<decltype(&cuLaunchKernel)>(sym(lib, DRV_STR(cuLaunchKernel)));
            r.get_error_string = reinterpret_cast<decltype(&cuGetErrorString)>(sym(lib, DRV_STR(cuGetErrorString)));
            return r;
        }();
        return d;
    }
};

void cu_check(CUresult res, const char* what) {
    if (res != CUDA_SUCCESS) {
        const char* msg = nullptr;
        CudaDrv::instance().get_error_string(res, &msg);
        TORCH_CHECK(false, "cptc_viterbi_ext CUDA driver error in ", what, ": ", msg ? msg : "unknown",
                    " (code=", static_cast<int>(res), ")");
    }
}

std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    TORCH_CHECK(ifs.is_open(), "cptc_viterbi_ext: failed to open fatbin: ", path);
    const std::streamsize size = ifs.tellg();
    TORCH_CHECK(size > 0, "cptc_viterbi_ext: empty fatbin: ", path);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(size));
    TORCH_CHECK(ifs.read(reinterpret_cast<char*>(buf.data()), size),
                "cptc_viterbi_ext: failed to read fatbin: ", path);
    return buf;
}

struct LaunchConfig {
    CUfunction fn = nullptr;
    int num_threads = 0;
    int shmem = 0;
    int blocks_per_sm = 0;
    int num_sms = 0;
};

struct ContextState {
    CUmodule mod_exl3 = nullptr;
    CUmodule mod_fp32 = nullptr;
    int num_sms = 0;
    std::map<std::string, CUfunction> funcs;
    std::map<std::string, LaunchConfig> launches;
};

std::mutex g_mtx;
std::string g_exl3_path;
std::string g_fp32_path;
std::vector<uint8_t> g_exl3_bytes;
std::vector<uint8_t> g_fp32_bytes;
std::map<CUcontext, ContextState> g_contexts;

void init_fatbins(const std::string& exl3_fatbin_path, const std::string& fp32_fatbin_path) {
    std::lock_guard<std::mutex> lock(g_mtx);
    g_exl3_path = exl3_fatbin_path;
    g_fp32_path = fp32_fatbin_path;
    g_exl3_bytes.clear();
    g_fp32_bytes.clear();
    g_contexts.clear();
}

ContextState& get_context_state_locked() {
    const auto& drv = CudaDrv::instance();
    CUcontext ctx = nullptr;
    cu_check(drv.ctx_get_current(&ctx), "cuCtxGetCurrent");
    TORCH_CHECK(ctx != nullptr, "cptc_viterbi_ext: no current CUDA context");
    auto it = g_contexts.find(ctx);
    if (it != g_contexts.end()) return it->second;

    TORCH_CHECK(!g_exl3_path.empty() && !g_fp32_path.empty(),
                "cptc_viterbi_ext: fatbin paths not initialized (call init_fatbins first)");
    if (g_exl3_bytes.empty()) g_exl3_bytes = read_binary_file(g_exl3_path);
    if (g_fp32_bytes.empty()) g_fp32_bytes = read_binary_file(g_fp32_path);

    ContextState st;
    cu_check(drv.module_load_data(&st.mod_exl3, g_exl3_bytes.data()), "cuModuleLoadData(exl3)");
    cu_check(drv.module_load_data(&st.mod_fp32, g_fp32_bytes.data()), "cuModuleLoadData(fp32)");
    CUdevice dev = 0;
    cu_check(drv.ctx_get_device(&dev), "cuCtxGetDevice");
    cu_check(drv.device_get_attribute(&st.num_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev),
             "cuDeviceGetAttribute(SM count)");
    auto [ins, _] = g_contexts.emplace(ctx, std::move(st));
    return ins->second;
}

CUfunction get_func_locked(ContextState& st, bool fp32_mod, const std::string& name) {
    auto it = st.funcs.find(name);
    if (it != st.funcs.end()) return it->second;
    CUfunction fn = nullptr;
    cu_check(CudaDrv::instance().module_get_function(&fn, fp32_mod ? st.mod_fp32 : st.mod_exl3, name.c_str()),
             ("cuModuleGetFunction(" + name + ")").c_str());
    st.funcs.emplace(name, fn);
    return fn;
}

int compute_shmem_bytes(int K, int L, const std::string& backend) {
    const int edges = 65536 >> K;
    if (backend == "exl3_opt") {
        const int cost_arrays = (K == 1 ? 1 : 2);
        return cost_arrays * edges * static_cast<int>(sizeof(uint16_t)) + L * static_cast<int>(sizeof(uint16_t)) + 64 + 128;
    }
    if (backend == "exl3_gen") {
        const int cost_arrays = (K >= 2 ? 2 : 0);
        return cost_arrays * edges * static_cast<int>(sizeof(uint16_t)) + L * static_cast<int>(sizeof(uint16_t)) + 64 + 128;
    }
    if (backend == "fp32_exact") {
        const int cost_arrays = (K == 1 ? 0 : (K == 2 ? 1 : 2));
        return cost_arrays * edges * static_cast<int>(sizeof(float)) + L * static_cast<int>(sizeof(float)) + 256;
    }
    TORCH_CHECK(false, "cptc_viterbi_ext: unknown backend: ", backend);
}

std::string kernel_name_for(int K, int L, const std::string& backend) {
    const bool row = (L != 256);
    if (backend == "exl3_opt") {
        if (row) {
            TORCH_CHECK(K >= 2 && K <= 4, "cptc_viterbi_ext: row mode instantiated for K=2..4");
            return "cptc_exl3_opt_row_k" + std::to_string(K);
        }
        TORCH_CHECK(K >= 1 && K <= 6, "cptc_viterbi_ext: exl3_opt instantiated for K=1..6");
        return "cptc_exl3_opt_k" + std::to_string(K);
    }
    if (backend == "exl3_gen") {
        if (row) {
            TORCH_CHECK(K >= 2 && K <= 4, "cptc_viterbi_ext: row mode instantiated for K=2..4");
            return "cptc_exl3_gen_row_k" + std::to_string(K);
        }
        TORCH_CHECK(K >= 1 && K <= 6, "cptc_viterbi_ext: exl3_gen instantiated for K=1..6");
        return "cptc_exl3_gen_k" + std::to_string(K);
    }
    if (backend == "fp32_exact") {
        if (row) {
            TORCH_CHECK(K >= 2 && K <= 4, "cptc_viterbi_ext: row mode instantiated for K=2..4");
            return "cptc_fp32_exact_row_k" + std::to_string(K);
        }
        TORCH_CHECK(K >= 1 && K <= 6, "cptc_viterbi_ext: fp32_exact instantiated for K=1..6");
        return "cptc_fp32_exact_k" + std::to_string(K);
    }
    TORCH_CHECK(false, "cptc_viterbi_ext: unknown backend: ", backend);
}

LaunchConfig get_launch_config(int /*device*/, int K, int L, const std::string& backend) {
    // Caller ensures the target CUDA device context is active via Python `with torch.cuda.device(dev):`.
    std::lock_guard<std::mutex> lock(g_mtx);
    auto& st = get_context_state_locked();
    const std::string key = backend + "_k" + std::to_string(K) + "_L" + std::to_string(L);
    auto it = st.launches.find(key);
    if (it != st.launches.end()) return it->second;

    const std::string kname = kernel_name_for(K, L, backend);
    const bool fp32_mod = (backend == "fp32_exact");
    CUfunction fn = get_func_locked(st, fp32_mod, kname);
    const int shmem = compute_shmem_bytes(K, L, backend);
    const auto& drv = CudaDrv::instance();
    cu_check(drv.func_set_attribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shmem),
             ("cuFuncSetAttribute(" + kname + ")").c_str());
    int max_threads = 0;
    cu_check(drv.func_get_attribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn),
             ("cuFuncGetAttribute(" + kname + ")").c_str());
    int blocks_per_sm = 0;
    cu_check(drv.occupancy_max_active_blocks(&blocks_per_sm, fn, max_threads, shmem),
             ("cuOccupancyMaxActiveBlocksPerMultiprocessor(" + kname + ")").c_str());
    TORCH_CHECK(blocks_per_sm >= 1, "cptc_viterbi_ext: kernel ", kname, " has 0 active blocks/SM with shmem=", shmem);
    LaunchConfig cfg{fn, max_threads, shmem, blocks_per_sm, st.num_sms};
    st.launches.emplace(key, cfg);
    return cfg;
}

bool row_length_ok(int L) {
    return L >= 16 && L <= 4096 && (L % 2 == 0);
}

// ---------------------------------------------------------------------------
// Python-exposed CUDA launch functions
// ---------------------------------------------------------------------------

std::tuple<std::string, int64_t, int64_t, int64_t, int64_t> query_scratch(
    int device, int K, int tile_len, const std::string& backend) {
    TORCH_CHECK(tile_len == 256 || row_length_ok(tile_len),
                "cptc_viterbi_ext: tile_len must be 256 or even in [16, 4096]");
    const LaunchConfig cfg = get_launch_config(device, K, tile_len, backend);
    const std::string layout = (backend == "exl3_gen") ? "gen_i16"
        : (backend == "fp32_exact"
            ? (K == 1 ? "bit_u8" : (K == 2 ? "crumb_u8" : ((K == 3 || K == 4) ? "nibble_u8" : "byte_u8")))
            : (K == 1 ? "bit_u8" : "byte_u8"));
    const int64_t wave = static_cast<int64_t>(cfg.blocks_per_sm) * static_cast<int64_t>(cfg.num_sms);
    return {layout, wave, cfg.shmem, cfg.num_threads, cfg.blocks_per_sm};
}

void validate_lut_cuda(const at::Tensor& lut_f16, const at::Tensor& anchor) {
    TORCH_CHECK(lut_f16.is_cuda() && lut_f16.is_contiguous() && lut_f16.device() == anchor.device(),
                "cptc_viterbi_ext: lut_f16 must be contiguous CUDA tensor on same device");
    TORCH_CHECK(lut_f16.scalar_type() == at::kHalf && lut_f16.dim() == 1 && lut_f16.numel() == 65536,
                "cptc_viterbi_ext: lut_f16 must be float16 shape (65536,)");
}

void quantize_tiles_exl3_lut(
    at::Tensor input_tiles,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    at::Tensor lut_f16,
    int K,
    bool optimized,
    int64_t stream_ptr) {
    TORCH_CHECK(input_tiles.is_cuda() && input_tiles.is_contiguous(), "input_tiles must be contiguous CUDA");
    TORCH_CHECK(input_tiles.dim() == 2, "input_tiles must be 2D");
    const int L = static_cast<int>(input_tiles.size(1));
    TORCH_CHECK(L == 256 || row_length_ok(L), "tile length must be 256 or even in [16, 4096]");
    TORCH_CHECK(output_tiles.sizes() == input_tiles.sizes() && output_indices.sizes() == input_tiles.sizes(),
                "output shape mismatch");
    TORCH_CHECK(input_tiles.scalar_type() == at::kFloat && output_tiles.scalar_type() == at::kFloat &&
                output_indices.scalar_type() == at::kShort, "dtype mismatch");
    TORCH_CHECK(temp_costs.scalar_type() == at::kHalf, "temp_costs must be float16");
    for (const auto& t : {output_tiles, output_indices, temp_costs, temp_edges}) {
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device() == input_tiles.device(),
                    "tensor must be contiguous CUDA on same device");
    }
    validate_lut_cuda(lut_f16, input_tiles);
    const int num_tiles = static_cast<int>(input_tiles.size(0));
    if (!num_tiles) return;

    const int edges = 65536 >> K;
    const std::string backend = optimized ? "exl3_opt" : "exl3_gen";
    const LaunchConfig cfg = get_launch_config(input_tiles.get_device(), K, L, backend);

    int64_t scratch_tiles = 0;
    if (optimized) {
        TORCH_CHECK(temp_edges.scalar_type() == at::kByte || temp_edges.scalar_type() == at::kShort,
                    "optimized temp_edges must be uint8 or int16");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(temp_edges.data_ptr()) % (K == 1 ? 4 : 2) == 0,
                    "optimized temp_edges alignment error");
        const int64_t history_bytes = static_cast<int64_t>(L) * edges / (K == 1 ? 8 : 1);
        scratch_tiles = (temp_edges.numel() * temp_edges.element_size()) / history_bytes;
    } else {
        TORCH_CHECK(temp_costs.dim() == 3 && temp_costs.size(1) == 2 && temp_costs.size(2) == edges,
                    "generic temp_costs shape mismatch");
        TORCH_CHECK(temp_edges.scalar_type() == at::kShort && temp_edges.dim() == 3 &&
                    temp_edges.size(1) == L && temp_edges.size(2) == edges,
                    "generic temp_edges shape mismatch");
        scratch_tiles = std::min<int64_t>(temp_costs.size(0), temp_edges.size(0));
    }
    const int64_t wave = static_cast<int64_t>(cfg.blocks_per_sm) * cfg.num_sms;
    const int max_batch_size = static_cast<int>(std::min<int64_t>(scratch_tiles, wave));
    TORCH_CHECK(max_batch_size > 0, "scratch must hold at least one tile");

    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));
    const float* in_base = input_tiles.data_ptr<float>();
    float* out_base = output_tiles.data_ptr<float>();
    uint16_t* idx_base = reinterpret_cast<uint16_t*>(output_indices.data_ptr<int16_t>());
    void* tc_ptr = temp_costs.data_ptr();
    void* te_ptr = temp_edges.data_ptr();
    const void* lut_ptr = lut_f16.const_data_ptr();
    int tile_len = L;

    for (int batch_i = 0; batch_i < num_tiles; batch_i += max_batch_size) {
        const int bsz = std::min(max_batch_size, num_tiles - batch_i);
        const float* ip = in_base + static_cast<int64_t>(L) * batch_i;
        float* op = out_base + static_cast<int64_t>(L) * batch_i;
        uint16_t* xp = idx_base + static_cast<int64_t>(L) * batch_i;
        void* params[] = {&ip, &op, &xp, &tc_ptr, &te_ptr, &lut_ptr, &tile_len};
        cu_check(CudaDrv::instance().launch_kernel(
                     cfg.fn, static_cast<unsigned>(bsz), 1, 1,
                     static_cast<unsigned>(cfg.num_threads), 1, 1,
                     static_cast<unsigned>(cfg.shmem), stream, params, nullptr),
                 "cuLaunchKernel(exl3_lut)");
    }
}

void quantize_tiles_fp32_exact(
    at::Tensor input_tiles,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    at::Tensor lut_f16,
    int K,
    int64_t stream_ptr) {
    TORCH_CHECK(input_tiles.is_cuda() && input_tiles.is_contiguous(), "input_tiles must be contiguous CUDA");
    TORCH_CHECK(input_tiles.dim() == 2, "input_tiles must be 2D");
    const int L = static_cast<int>(input_tiles.size(1));
    TORCH_CHECK(L == 256 || row_length_ok(L), "tile length must be 256 or even in [16, 4096]");
    TORCH_CHECK(output_tiles.sizes() == input_tiles.sizes() && output_indices.sizes() == input_tiles.sizes(),
                "output shape mismatch");
    TORCH_CHECK(input_tiles.scalar_type() == at::kFloat && output_tiles.scalar_type() == at::kFloat &&
                output_indices.scalar_type() == at::kShort, "dtype mismatch");
    TORCH_CHECK(temp_costs.scalar_type() == at::kFloat, "fp32_exact temp_costs must be float32");
    for (const auto& t : {output_tiles, output_indices, temp_costs, temp_edges}) {
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device() == input_tiles.device(),
                    "tensor must be contiguous CUDA on same device");
    }
    validate_lut_cuda(lut_f16, input_tiles);
    const int num_tiles = static_cast<int>(input_tiles.size(0));
    if (!num_tiles) return;

    const int edges = 65536 >> K;
    const LaunchConfig cfg = get_launch_config(input_tiles.get_device(), K, L, "fp32_exact");
    TORCH_CHECK(temp_edges.scalar_type() == at::kByte, "fp32_exact temp_edges must be uint8");
    const int align_req = (K == 1 || K == 2) ? 4 : 2;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(temp_edges.data_ptr()) % align_req == 0,
                "fp32_exact temp_edges alignment error");
    const int edges_per_byte = (K == 1) ? 8 : ((K == 2) ? 4 : ((K == 3 || K == 4) ? 2 : 1));
    const int64_t history_bytes = static_cast<int64_t>(L) * (edges / edges_per_byte);
    int64_t scratch_tiles = (temp_edges.numel() * temp_edges.element_size()) / history_bytes;
    if (K == 1) {
        TORCH_CHECK(temp_costs.numel() >= 2LL * edges, "K=1 fp32_exact requires global temp_costs");
        scratch_tiles = std::min<int64_t>(scratch_tiles, temp_costs.numel() / (2LL * edges));
    }
    const int64_t wave = static_cast<int64_t>(cfg.blocks_per_sm) * cfg.num_sms;
    const int max_batch_size = static_cast<int>(std::min<int64_t>(scratch_tiles, wave));
    TORCH_CHECK(max_batch_size > 0, "scratch must hold at least one tile");

    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));
    const float* in_base = input_tiles.data_ptr<float>();
    float* out_base = output_tiles.data_ptr<float>();
    uint16_t* idx_base = reinterpret_cast<uint16_t*>(output_indices.data_ptr<int16_t>());
    void* tc_ptr = temp_costs.data_ptr();
    void* te_ptr = temp_edges.data_ptr();
    const void* lut_ptr = lut_f16.const_data_ptr();
    int tile_len = L;

    for (int batch_i = 0; batch_i < num_tiles; batch_i += max_batch_size) {
        const int bsz = std::min(max_batch_size, num_tiles - batch_i);
        const float* ip = in_base + static_cast<int64_t>(L) * batch_i;
        float* op = out_base + static_cast<int64_t>(L) * batch_i;
        uint16_t* xp = idx_base + static_cast<int64_t>(L) * batch_i;
        void* params[] = {&ip, &op, &xp, &tc_ptr, &te_ptr, &lut_ptr, &tile_len};
        cu_check(CudaDrv::instance().launch_kernel(
                     cfg.fn, static_cast<unsigned>(bsz), 1, 1,
                     static_cast<unsigned>(cfg.num_threads), 1, 1,
                     static_cast<unsigned>(cfg.shmem), stream, params, nullptr),
                 "cuLaunchKernel(fp32_exact)");
    }
}

void encode_gptq_cached(
    at::Tensor blocks_rev,
    at::Tensor prepared_lut_f16,
    at::Tensor path_out,
    at::Tensor back_buf,
    c10::optional<at::Tensor> global_cost_opt,
    int K,
    int64_t stream_ptr) {
    TORCH_CHECK(K >= 2 && K <= 4, "cptc_gptq_cached instantiated for K=2,3,4");
    TORCH_CHECK(blocks_rev.is_cuda() && blocks_rev.is_contiguous() && blocks_rev.scalar_type() == at::kFloat,
                "blocks_rev must be contiguous float32 CUDA");
    TORCH_CHECK(blocks_rev.dim() == 2, "blocks_rev must be 2D");
    const int n_blocks = static_cast<int>(blocks_rev.size(0));
    const int length = static_cast<int>(blocks_rev.size(1));
    TORCH_CHECK(length == 128 || length == 256, "GPTQModel kernel supports length 128 or 256");
    const int prefixes = 65536 >> K;
    TORCH_CHECK(prepared_lut_f16.is_cuda() && prepared_lut_f16.is_contiguous() &&
                prepared_lut_f16.scalar_type() == at::kHalf && prepared_lut_f16.dim() == 3 &&
                prepared_lut_f16.size(0) == (1 << (K - 1)) && prepared_lut_f16.size(1) == prefixes &&
                prepared_lut_f16.size(2) == 2,
                "prepared_lut_f16 shape mismatch");
    TORCH_CHECK(path_out.is_cuda() && path_out.is_contiguous() && path_out.scalar_type() == at::kInt &&
                path_out.sizes() == blocks_rev.sizes(),
                "path_out must be int32 matching blocks_rev");
    TORCH_CHECK(back_buf.is_cuda() && back_buf.is_contiguous() && back_buf.scalar_type() == at::kByte &&
                back_buf.numel() >= static_cast<int64_t>(n_blocks) * length * prefixes,
                "back_buf too small");
    if (!n_blocks) return;

    const int cost_stride = prefixes + (1 << K);
    const bool use_global = (prefixes > 4096);
    float* global_ptr = nullptr;
    int shared_bytes = 2 * cost_stride * static_cast<int>(sizeof(float));
    if (use_global) {
        TORCH_CHECK(global_cost_opt.has_value() && global_cost_opt->is_cuda() &&
                    global_cost_opt->is_contiguous() && global_cost_opt->scalar_type() == at::kFloat &&
                    global_cost_opt->numel() >= static_cast<int64_t>(n_blocks) * 2 * cost_stride,
                    "GPTQModel K=2/3 requires global_cost buffer (prefixes > 4096)");
        global_ptr = global_cost_opt->data_ptr<float>();
        shared_bytes = 0;
    }

    CUfunction fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        auto& st = get_context_state_locked();
        fn = get_func_locked(st, false, "cptc_gptq_cached_k" + std::to_string(K));
    }
    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));
    const float* ip = blocks_rev.data_ptr<float>();
    const void* cp = prepared_lut_f16.const_data_ptr();
    int32_t* pp = path_out.data_ptr<int32_t>();
    uint8_t* bp = back_buf.data_ptr<uint8_t>();
    int len_arg = length;
    void* params[] = {&ip, &cp, &pp, &bp, &global_ptr, &len_arg};
    cu_check(CudaDrv::instance().launch_kernel(
                 fn, static_cast<unsigned>(n_blocks), 1, 1, 512, 1, 1,
                 static_cast<unsigned>(shared_bytes), stream, params, nullptr),
             "cuLaunchKernel(gptq_cached)");
}

void decode_lut(at::Tensor input_indices, at::Tensor output_tiles, at::Tensor lut_f16, int64_t stream_ptr) {
    TORCH_CHECK(input_indices.is_cuda() && input_indices.is_contiguous() &&
                input_indices.scalar_type() == at::kShort, "input_indices must be contiguous int16 CUDA");
    TORCH_CHECK(output_tiles.is_cuda() && output_tiles.is_contiguous() &&
                output_tiles.device() == input_indices.device() &&
                output_tiles.sizes() == input_indices.sizes(), "output_tiles layout mismatch");
    TORCH_CHECK(output_tiles.scalar_type() == at::kFloat || output_tiles.scalar_type() == at::kHalf,
                "output_tiles must be float32 or float16");
    validate_lut_cuda(lut_f16, input_indices);
    const int64_t numel = input_indices.numel();
    if (!numel) return;

    const bool is_f32 = (output_tiles.scalar_type() == at::kFloat);
    CUfunction fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        auto& st = get_context_state_locked();
        fn = get_func_locked(st, false, is_f32 ? "cptc_decode_lut_f32" : "cptc_decode_lut_f16");
    }
    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));
    const uint16_t* ip = reinterpret_cast<const uint16_t*>(input_indices.data_ptr<int16_t>());
    void* op = output_tiles.data_ptr();
    const void* lp = lut_f16.const_data_ptr();
    int64_t n = numel;
    unsigned grid = static_cast<unsigned>((numel + 255) / 256);
    void* params[] = {&ip, &op, &lp, &n};
    cu_check(CudaDrv::instance().launch_kernel(fn, grid, 1, 1, 256, 1, 1, 0, stream, params, nullptr),
             "cuLaunchKernel(decode_lut)");
}

// ---------------------------------------------------------------------------
// Software IEEE-754 FP16 helpers for bit-exact CPU simulation
// ---------------------------------------------------------------------------

inline uint16_t fp32_to_fp16_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t hmant = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (hmant & 1u))) hmant += 1u;
        return static_cast<uint16_t>(sign | hmant);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h += 1u;
    return static_cast<uint16_t>(h);
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFu;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

inline uint16_t fp16_sub_rn(uint16_t a, uint16_t b) {
    return fp32_to_fp16_rn(fp16_to_fp32(a) - fp16_to_fp32(b));
}

inline uint16_t fp16_mul_rn(uint16_t a, uint16_t b) {
    return fp32_to_fp16_rn(fp16_to_fp32(a) * fp16_to_fp32(b));
}

inline uint16_t fp16_fma_rn(uint16_t a, uint16_t b, uint16_t c) {
    // Exact double-precision FMA rounded once to IEEE FP16 (safe because fp16 products need <= 22 bits).
    const double da = static_cast<double>(fp16_to_fp32(a));
    const double db = static_cast<double>(fp16_to_fp32(b));
    const double dc = static_cast<double>(fp16_to_fp32(c));
    return fp32_to_fp16_rn(static_cast<float>(std::fma(da, db, dc)));
}

inline bool fp16_lt(uint16_t a, uint16_t b) {
    const float fa = fp16_to_fp32(a);
    const float fb = fp16_to_fp32(b);
    return fa < fb;
}

inline uint32_t bit_reverse32(uint32_t x) {
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
    return (x << 16) | (x >> 16);
}

inline int exl3_argmin_cost_u16(const uint16_t* costs, int edges) {
    uint32_t best = 0x7c00ffffu;
    for (int e = 0; e < edges; ++e) {
        const unsigned v = static_cast<unsigned>(e & 1023);
        const unsigned rank = ((bit_reverse32(v >> 5) >> 27) << 10) |
                              ((bit_reverse32(v & 31) >> 27) << 5) |
                              static_cast<unsigned>(e >> 10);
        const unsigned key = (static_cast<unsigned>(costs[e]) << 16) | rank;
        if (key < best) best = key;
    }
    if (best >= 0x7c000000u) return 0;
    const unsigned rank = best & 65535u;
    const unsigned v = ((bit_reverse32(rank >> 10) >> 27) << 5) |
                       (bit_reverse32((rank >> 5) & 31) >> 27);
    return static_cast<int>(((rank & 31u) << 10) | v);
}

// ---------------------------------------------------------------------------
// Bit-exact C++ CPU simulators (no GPU / no CUDA driver calls)
// ---------------------------------------------------------------------------

#pragma float_control(precise, on, push)
#pragma fp_contract(off)

std::tuple<at::Tensor, at::Tensor> cpu_viterbi_fp32_exact(
    at::Tensor input_tiles, at::Tensor lut_f32, int K) {
    TORCH_CHECK(input_tiles.device().is_cpu() && lut_f32.device().is_cpu(), "CPU tensors required");
    TORCH_CHECK(input_tiles.dim() == 2 && input_tiles.scalar_type() == at::kFloat, "input_tiles must be 2D float32");
    TORCH_CHECK(lut_f32.dim() == 1 && lut_f32.numel() == 65536 && lut_f32.scalar_type() == at::kFloat,
                "lut_f32 must be float32 (65536,)");
    TORCH_CHECK(K >= 1 && K <= 6, "K must be in [1, 6]");
    input_tiles = input_tiles.contiguous();
    lut_f32 = lut_f32.contiguous();
    const int64_t N = input_tiles.size(0);
    const int L = static_cast<int>(input_tiles.size(1));
    TORCH_CHECK(L >= 16 && L % 2 == 0, "L must be even and >= 16");

    auto out_w = at::empty_like(input_tiles);
    auto out_i = at::empty({N, L}, input_tiles.options().dtype(at::kShort));
    const float* in_ptr = input_tiles.data_ptr<float>();
    const float* lut = lut_f32.data_ptr<float>();
    float* ow_ptr = out_w.data_ptr<float>();
    int16_t* oi_ptr = out_i.data_ptr<int16_t>();

    const int Kr = 16 - K;
    const int max_q = 1 << K;
    const int edges = 65536 >> K;
    const float inf = std::numeric_limits<float>::infinity();

    std::vector<float> cost_a(edges), cost_b(edges);
    std::vector<uint8_t> back(static_cast<size_t>(L) * edges);

    for (int64_t n = 0; n < N; ++n) {
        const float* x = in_ptr + n * L;
        float* ow = ow_ptr + n * L;
        int16_t* oi = oi_ptr + n * L;

        auto run_forward = [&](int roll, int pre_state) -> const float* {
            float* cur = cost_a.data();
            float* prv = cost_b.data();
            for (int i = 0; i < L; ++i) {
                const int ri = (i + roll >= L) ? (i + roll - L) : (i + roll);
                std::swap(cur, prv);
                const float w = x[ri];
                uint8_t* brow = back.data() + static_cast<size_t>(ri) * edges;
                for (int out = 0; out < edges; ++out) {
                    float best = inf;
                    int best_c = 0;
                    for (int c = 0; c < max_q; ++c) {
                        const int state = (c << Kr) | out;
                        const int pred = state >> K;
                        const float d = w - lut[state];
                        float e = d * d;
                        if (i == 0) {
                            if (pre_state >= 0 && pred != pre_state) e = inf;
                        } else {
                            e = e + prv[pred];
                        }
                        if (e < best) {
                            best = e;
                            best_c = c;
                        }
                    }
                    cur[out] = best;
                    brow[out] = static_cast<uint8_t>(best_c);
                }
            }
            return cur;
        };

        auto run_backward = [&](int roll, bool write, int edge) -> int {
            for (int i = L - 1; i >= 0; --i) {
                const int ri = (i + roll >= L) ? (i + roll - L) : (i + roll);
                const int branch = back[static_cast<size_t>(ri) * edges + edge];
                const int prev_edge = ((branch & (max_q - 1)) << (16 - 2 * K)) | (edge >> K);
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write) {
                    oi[ri] = static_cast<int16_t>(static_cast<uint16_t>(encoded));
                    ow[ri] = lut[encoded];
                } else if (ri == 0) {
                    break;
                }
            }
            return edge;
        };

        const float* final_c = run_forward(L / 2, -1);
        const int ri_last = L / 2 - 1;
        float best_c = inf;
        int best_s = 0x7fffffff;
        const uint8_t* last_brow = back.data() + static_cast<size_t>(ri_last) * edges;
        for (int e = 0; e < edges; ++e) {
            const float c = final_c[e];
            const int s = (static_cast<int>(last_brow[e]) << Kr) | e;
            if (c < best_c || (c == best_c && s < best_s)) {
                best_c = c;
                best_s = s;
            }
        }
        const int init_hi = (best_s == 0x7fffffff) ? 0 : (best_s & (edges - 1));
        const int end_state = run_backward(L / 2, false, init_hi);
        run_forward(0, end_state);
        run_backward(0, true, end_state);
    }
    return {out_w, out_i};
}

#pragma float_control(pop)

std::tuple<at::Tensor, at::Tensor> cpu_viterbi_exl3_fp16(
    at::Tensor input_tiles, at::Tensor lut_f16, int K, bool optimized) {
    TORCH_CHECK(input_tiles.device().is_cpu() && lut_f16.device().is_cpu(), "CPU tensors required");
    TORCH_CHECK(input_tiles.dim() == 2 && input_tiles.scalar_type() == at::kFloat, "input_tiles must be 2D float32");
    TORCH_CHECK(lut_f16.dim() == 1 && lut_f16.numel() == 65536 && lut_f16.scalar_type() == at::kHalf,
                "lut_f16 must be float16 (65536,)");
    TORCH_CHECK(K >= 1 && K <= 6, "K must be in [1, 6]");
    input_tiles = input_tiles.contiguous();
    lut_f16 = lut_f16.contiguous();
    const int64_t N = input_tiles.size(0);
    const int L = static_cast<int>(input_tiles.size(1));
    TORCH_CHECK(L >= 16 && L % 2 == 0, "L must be even and >= 16");

    auto out_w = at::empty_like(input_tiles);
    auto out_i = at::empty({N, L}, input_tiles.options().dtype(at::kShort));
    const float* in_ptr = input_tiles.data_ptr<float>();
    const uint16_t* lut = reinterpret_cast<const uint16_t*>(lut_f16.data_ptr<at::Half>());
    float* ow_ptr = out_w.data_ptr<float>();
    int16_t* oi_ptr = out_i.data_ptr<int16_t>();

    const int Kr = 16 - K;
    const int max_q = 1 << K;
    const int edges = 65536 >> K;
    constexpr uint16_t h_inf = 0x7c00u;

    std::vector<uint16_t> cost_a(edges), cost_b(edges), tile_h(L);
    std::vector<uint16_t> back(static_cast<size_t>(L) * edges);
    const bool use_packed_min = optimized && (K >= 4);

    for (int64_t n = 0; n < N; ++n) {
        const float* x = in_ptr + n * L;
        float* ow = ow_ptr + n * L;
        int16_t* oi = oi_ptr + n * L;
        for (int i = 0; i < L; ++i) tile_h[i] = fp32_to_fp16_rn(x[i]);

        auto run_forward = [&](int roll, int pre_state) -> const uint16_t* {
            uint16_t* cur = cost_a.data();
            uint16_t* prv = cost_b.data();
            for (int i = 0; i < L; ++i) {
                const int ri = (i + roll >= L) ? (i + roll - L) : (i + roll);
                std::swap(cur, prv);
                const uint16_t w = tile_h[ri];
                uint16_t* brow = back.data() + static_cast<size_t>(ri) * edges;
                for (int out = 0; out < edges; ++out) {
                    if (use_packed_min) {
                        uint32_t best = 0x7c00ffffu;
                        for (int c = 0; c < max_q; ++c) {
                            const int state = (c << Kr) | out;
                            const int pred = state >> K;
                            const uint16_t d = fp16_sub_rn(lut[state], w);
                            uint16_t err = (i == 0) ? fp16_mul_rn(d, d) : fp16_fma_rn(d, d, prv[pred]);
                            if (i == 0 && pre_state >= 0 && pred != pre_state) err = h_inf;
                            const uint32_t key = (static_cast<uint32_t>(err) << 16) | static_cast<uint32_t>(pred);
                            if (key < best) best = key;
                        }
                        cur[out] = static_cast<uint16_t>(best >> 16);
                        brow[out] = static_cast<uint16_t>(best & 0xFFFFu);
                    } else {
                        uint16_t best_err = h_inf;
                        int best_pred = 0;
                        for (int c = 0; c < max_q; ++c) {
                            const int state = (c << Kr) | out;
                            const int pred = state >> K;
                            const uint16_t d = fp16_sub_rn(lut[state], w);
                            uint16_t err = (i == 0) ? fp16_mul_rn(d, d) : fp16_fma_rn(d, d, prv[pred]);
                            if (i == 0 && pre_state >= 0 && pred != pre_state) err = h_inf;
                            if (c == 0 || fp16_lt(err, best_err)) {
                                best_err = err;
                                best_pred = pred;
                            }
                        }
                        cur[out] = best_err;
                        brow[out] = static_cast<uint16_t>(best_pred);
                    }
                }
            }
            return cur;
        };

        auto run_backward = [&](int roll, bool write, int edge) -> int {
            for (int i = L - 1; i >= 0; --i) {
                const int ri = (i + roll >= L) ? (i + roll - L) : (i + roll);
                const int raw_pred = back[static_cast<size_t>(ri) * edges + edge];
                const int branch = (raw_pred >> (16 - 2 * K)) & (max_q - 1);
                const int prev_edge = (branch << (16 - 2 * K)) | (edge >> K);
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write) {
                    oi[ri] = static_cast<int16_t>(static_cast<uint16_t>(encoded));
                    ow[ri] = fp16_to_fp32(lut[encoded]);
                } else if (ri == 0) {
                    break;
                }
            }
            return edge;
        };

        const uint16_t* final_c = run_forward(L / 2, -1);
        const int end_state = run_backward(L / 2, false, exl3_argmin_cost_u16(final_c, edges));
        run_forward(0, end_state);
        run_backward(0, true, end_state);
    }
    return {out_w, out_i};
}

std::tuple<at::Tensor, at::Tensor> cpu_viterbi_gptq_fp32(
    at::Tensor input_tiles, at::Tensor lut_f16, int K) {
    // Exact CPU mirror of GPTQModel encode_kernel<K, true, false, false> with EXL3 flip orientation bridge.
    TORCH_CHECK(input_tiles.device().is_cpu() && lut_f16.device().is_cpu(), "CPU tensors required");
    TORCH_CHECK(input_tiles.dim() == 2 && input_tiles.scalar_type() == at::kFloat, "input_tiles must be 2D float32");
    TORCH_CHECK(lut_f16.dim() == 1 && lut_f16.numel() == 65536 && lut_f16.scalar_type() == at::kHalf,
                "lut_f16 must be float16 (65536,)");
    TORCH_CHECK(K >= 1 && K <= 6, "K must be in [1, 6]");
    input_tiles = input_tiles.contiguous();
    lut_f16 = lut_f16.contiguous();
    const int64_t N = input_tiles.size(0);
    const int L = static_cast<int>(input_tiles.size(1));
    TORCH_CHECK(L == 128 || L == 256, "L must be 128 or 256");

    auto out_w = at::empty_like(input_tiles);
    auto out_i = at::empty({N, L}, input_tiles.options().dtype(at::kShort));
    const float* in_ptr = input_tiles.data_ptr<float>();
    const uint16_t* lut_h = reinterpret_cast<const uint16_t*>(lut_f16.data_ptr<at::Half>());
    float* ow_ptr = out_w.data_ptr<float>();
    int16_t* oi_ptr = out_i.data_ptr<int16_t>();

    const int choices = 1 << K;
    const int prefixes = 65536 >> K;
    const int mask = prefixes - 1;
    const float inf = std::numeric_limits<float>::infinity();

    std::vector<float> rev_in(L), cost_a(prefixes), cost_b(prefixes);
    std::vector<uint8_t> back(static_cast<size_t>(L) * prefixes);
    std::vector<int32_t> path(L);

    for (int64_t n = 0; n < N; ++n) {
        const float* x = in_ptr + n * L;
        for (int t = 0; t < L; ++t) rev_in[t] = x[L - 1 - t];

        int overlap = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const int first = pass == 0 ? L / 2 : 0;
            const int pinned = pass ? overlap : -1;
            for (int t = 0; t < L; ++t) {
                const float target = rev_in[t ^ first];
                const float* prev = (t & 1) ? cost_a.data() : cost_b.data();
                float* curr = (t & 1) ? cost_b.data() : cost_a.data();
                for (int p = 0; p < prefixes; ++p) {
                    float best = inf;
                    int selected = 0;
                    for (int u = 0; u < choices; ++u) {
                        const int state = (p << K) | u;
                        const float diff = target - fp16_to_fp32(lut_h[state]);
                        float score = diff * diff;
                        if (t != 0)
                            score += prev[state & mask];
                        else if (pass && pinned != (state & mask))
                            score = inf;
                        if (score < best) {
                            best = score;
                            selected = u;
                        }
                    }
                    curr[p] = best;
                    if (t >= first) back[static_cast<size_t>(t) * prefixes + p] = static_cast<uint8_t>(selected);
                }
            }
            int prefix = pinned;
            if (pass == 0) {
                const float* final_c = ((L - 1) & 1) ? cost_b.data() : cost_a.data();
                float best = inf;
                int index = prefixes;
                for (int p = 0; p < prefixes; ++p) {
                    if (final_c[p] < best || (final_c[p] == best && p < index)) {
                        best = final_c[p];
                        index = p;
                    }
                }
                prefix = index;
            }
            for (int t = L - 1; t >= first; --t) {
                const int sel = back[static_cast<size_t>(t) * prefixes + prefix];
                const int state = (prefix << K) | sel;
                prefix = state & mask;
                if (pass) path[t] = state;
            }
            if (pass == 0) overlap = prefix;
        }
        float* ow = ow_ptr + n * L;
        int16_t* oi = oi_ptr + n * L;
        for (int t = 0; t < L; ++t) {
            const int st = path[L - 1 - t];
            oi[t] = static_cast<int16_t>(static_cast<uint16_t>(st));
            ow[t] = fp16_to_fp32(lut_h[st]);
        }
    }
    return {out_w, out_i};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_fatbins", &init_fatbins, py::arg("exl3_fatbin_path"), py::arg("fp32_fatbin_path"));
    m.def("query_scratch", &query_scratch,
          py::arg("device"), py::arg("K"), py::arg("tile_len"), py::arg("backend"));
    m.def("quantize_tiles_exl3_lut", &quantize_tiles_exl3_lut,
          py::arg("input_tiles"), py::arg("output_tiles"), py::arg("output_indices"),
          py::arg("temp_costs"), py::arg("temp_edges"), py::arg("lut_f16"),
          py::arg("K"), py::arg("optimized"), py::arg("stream_ptr") = 0);
    m.def("quantize_tiles_fp32_exact", &quantize_tiles_fp32_exact,
          py::arg("input_tiles"), py::arg("output_tiles"), py::arg("output_indices"),
          py::arg("temp_costs"), py::arg("temp_edges"), py::arg("lut_f16"),
          py::arg("K"), py::arg("stream_ptr") = 0);
    m.def("encode_gptq_cached", &encode_gptq_cached,
          py::arg("blocks_rev"), py::arg("prepared_lut_f16"), py::arg("path_out"),
          py::arg("back_buf"), py::arg("global_cost_opt"), py::arg("K"),
          py::arg("stream_ptr") = 0);
    m.def("decode_lut", &decode_lut,
          py::arg("input_indices"), py::arg("output_tiles"), py::arg("lut_f16"),
          py::arg("stream_ptr") = 0);
    m.def("cpu_viterbi_fp32_exact", &cpu_viterbi_fp32_exact,
          py::arg("input_tiles"), py::arg("lut_f32"), py::arg("K"));
    m.def("cpu_viterbi_exl3_fp16", &cpu_viterbi_exl3_fp16,
          py::arg("input_tiles"), py::arg("lut_f16"), py::arg("K"), py::arg("optimized"));
    m.def("cpu_viterbi_gptq_fp32", &cpu_viterbi_gptq_fp32,
          py::arg("input_tiles"), py::arg("lut_f16"), py::arg("K"));
}
