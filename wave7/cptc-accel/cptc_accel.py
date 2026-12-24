"""Study-only Python adapter for the accelerated offline CPTC encoder (runs/cptc-accel/).

Exposes a drop-in `make_quantize_tiles` matching `runs/wave6-cptc/cptc_lib.py`'s callable contract:
    (tiles [N, L] float32, quant_args: dict) -> (reconstructed_tiles [N, L] float32, states [N, L] int16)

Backends:
  - "exl3_lut_fp16"    : MIT-adapted ExLlamaV3 fused Viterbi with explicit 65,536-entry FP16 LUT
                         (matches stock exllamav3_ext arithmetic; exl3_mode in {"auto", "optimized", "generic"}).
  - "cptc_lut_fp32"    : Bit-exact IEEE-754 FP32 fused CUDA Viterbi matching cptc_lib.encode_tiles
                         (compiled with --fmad=false and strict < / (cost, state) tie-breaking).
  - "gptq_native_fp32" : Apache-2.0 GPTQModel Cached=true Viterbi kernel with EXL3 flip orientation bridge
                         (gptq_chunk_mode in {"stock", "uncapped"}).
  - "reference"        : Delegates directly to runs/wave6-cptc/cptc_lib.encode_tiles.

Safety guarantees:
  - NEVER initializes CUDA on import or CPU calls.
  - Every kernel launch passes the caller's explicit LUT (no global codebook-ID cache aliasing K or tables).
  - On CPU tensors, routes to the bit-exact C++ CPU simulators inside cptc_viterbi_ext.
"""
from __future__ import annotations

import contextlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch  # noqa: F401  (imported first so torch/lib DLL search path is active on Windows)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = HERE / "build"

_EXT = None


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    pyd = BUILD / "cptc_viterbi_ext.cp311-win_amd64.pyd"
    if not pyd.is_file():
        raise FileNotFoundError(
            f"Compiled extension not found at {pyd}. Run:\n"
            f"  $env:CUDA_VISIBLE_DEVICES=''; .\\venvs\\ergo-quant\\Scripts\\python.exe -B runs/cptc-accel/build.py"
        )
    spec = importlib.util.spec_from_file_location("cptc_viterbi_ext", str(pyd))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from {pyd}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.init_fatbins(
        str(BUILD / "kernels_exl3_lut.fatbin"),
        str(BUILD / "kernels_fp32_exact.fatbin"),
    )
    _EXT = mod
    return mod


def get_ext():
    """Return the loaded cptc_viterbi_ext module (never touches CUDA driver)."""
    return _load_ext()


def verify_lut_fp16_exact(lut: torch.Tensor) -> None:
    """Assert that every entry of a 65,536-entry LUT is finite and lossless in IEEE FP16."""
    if lut.ndim != 1 or lut.numel() != 65536:
        raise ValueError(f"LUT must have shape (65536,), got {tuple(lut.shape)}")
    f32 = lut.detach().float()
    if not bool(torch.isfinite(f32).all()):
        raise ValueError("LUT contains non-finite entries")
    rt = f32.half().float()
    if not bool(torch.equal(f32, rt)):
        max_diff = float((f32 - rt).abs().max())
        raise ValueError(f"LUT is not exact in IEEE FP16 (max |diff| = {max_diff:.3e})")


# Scratch cache keyed explicitly by (device_str, K, tile_len, backend_tag, chunk_cap).
# Never caches codebook values or LUT pointers.
_SCRATCH_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
_GPTQ_SCRATCH_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor | None]] = {}


def clear_scratch_cache() -> None:
    _SCRATCH_CACHE.clear()
    _GPTQ_SCRATCH_CACHE.clear()


def _get_scratch(device: torch.device, K: int, tile_len: int, backend_tag: str) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), K, tile_len, backend_tag)
    if key in _SCRATCH_CACHE:
        return _SCRATCH_CACHE[key]
    ext = _load_ext()
    dev_idx = device.index if device.index is not None else 0
    with torch.cuda.device(dev_idx):
        layout, wave, _shmem, _nt, _bpsm = ext.query_scratch(dev_idx, K, tile_len, backend_tag)
    edges = 65536 >> K
    if layout == "gen_i16":
        max_bsz = min(wave, 256 if K < 4 else wave)
        tc = torch.empty((max_bsz, 2, edges), dtype=torch.half, device=device)
        te = torch.empty((max_bsz, tile_len, edges), dtype=torch.short, device=device)
    elif backend_tag == "exl3_opt":
        hist_cols = edges // (8 if K == 1 else 1)
        tc = torch.empty((1,), dtype=torch.half, device=device)
        te = torch.empty((wave, tile_len, hist_cols), dtype=torch.uint8, device=device)
    elif backend_tag == "fp32_exact":
        edges_per_byte = {"bit_u8": 8, "crumb_u8": 4, "nibble_u8": 2, "byte_u8": 1}.get(layout)
        if edges_per_byte is None:
            raise ValueError(f"Unknown fp32_exact layout: {layout}")
        hist_cols = edges // edges_per_byte
        if K == 1:
            tc = torch.empty((wave, 2, edges), dtype=torch.float32, device=device)
        else:
            tc = torch.empty((1,), dtype=torch.float32, device=device)
        te = torch.empty((wave, tile_len, hist_cols), dtype=torch.uint8, device=device)
    else:
        raise ValueError(f"Unknown backend_tag: {backend_tag}")
    _SCRATCH_CACHE[key] = (tc, te)
    return tc, te


def _prepare_gptq_table(lut_f16: torch.Tensor, K: int) -> torch.Tensor:
    return lut_f16.view(65536 >> K, -1, 2).transpose(0, 1).contiguous()


def _gptq_chunk_size(K: int, tile_len: int, mode: str) -> int:
    prefixes = 65536 >> K
    if mode == "stock":
        # Matches ModelCloud/GPTQModel cptc.py _encode_batch_size (_SCRATCH_BYTES = 128 MiB)
        per_block = tile_len * prefixes + 12 * 65536
        return min(4096, max(1, (128 << 20) // per_block))
    if mode == "uncapped":
        # Larger batch cap bounded so back_buf stays <= 512 MiB
        per_block = tile_len * prefixes
        return min(4096, max(1, (512 << 20) // per_block))
    raise ValueError(f"Unknown gptq_chunk_mode: {mode}")


def _get_gptq_scratch(
    device: torch.device, K: int, tile_len: int, max_blocks: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    key = (str(device), K, tile_len, max_blocks)
    if key in _GPTQ_SCRATCH_CACHE:
        return _GPTQ_SCRATCH_CACHE[key]
    prefixes = 65536 >> K
    back = torch.empty((max_blocks, tile_len, prefixes), dtype=torch.uint8, device=device)
    gcost = None
    if prefixes > 4096:
        cost_stride = prefixes + (1 << K)
        gcost = torch.empty((max_blocks, 2 * cost_stride), dtype=torch.float32, device=device)
    _GPTQ_SCRATCH_CACHE[key] = (back, gcost)
    return back, gcost


def _select_exl3_optimized(K: int, exl3_mode: str) -> bool:
    if exl3_mode == "optimized":
        return True
    if exl3_mode == "generic":
        return False
    if exl3_mode == "auto":
        # Empirically tuned on RTX 4090 (SM89, runs/cptc-accel/gpu_qualification.json):
        #   - K=2: optimized wins (2.28s vs 3.39s up; 2.19s vs 3.31s down)
        #   - K=3: generic wins   (1.96s vs 2.41s up; 1.88s vs 2.32s down) -- matches ExLlamaV3 SM89 dispatch!
        #   - K=4: optimized wins (1.22s vs 1.80s up; 1.14s vs 1.72s down) -- 1.03x-1.04x mul1!
        return K != 3
    raise ValueError(f"Unknown exl3_mode: {exl3_mode}")


def decode_with_lut(indices: torch.Tensor, lut: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode signed int16 EXL3-convention states through an explicit 65,536-entry LUT."""
    if not indices.is_cuda:
        st = indices.long() & 0xFFFF
        return lut.to(device=indices.device, dtype=out_dtype)[st]
    ext = _load_ext()
    verify_lut_fp16_exact(lut)
    lut_f16 = lut.to(device=indices.device, dtype=torch.half).contiguous()
    out = torch.empty(indices.shape, dtype=out_dtype, device=indices.device)
    with torch.cuda.device(indices.device):
        stream_ptr = int(torch.cuda.current_stream(indices.device).cuda_stream)
        ext.decode_lut(indices.contiguous(), out, lut_f16, stream_ptr)
    return out


def make_quantize_tiles(
    lut_by_k: dict[int, torch.Tensor],
    stats: dict[str, Any] | None = None,
    backend: str = "exl3_lut_fp16",
    exl3_mode: str = "auto",
    gptq_chunk_mode: str = "stock",
):
    """Drop-in replacement for exllamav3 quantize_tiles / quantize_tiles_multigpu.

    Every closure owns its own validated LUT copies keyed by (K, device).
    Never reads quant_args["mul1"] or any global codebook-ID cache.
    """
    if backend not in ("exl3_lut_fp16", "cptc_lut_fp32", "gptq_native_fp32", "reference"):
        raise ValueError(f"Unknown backend: {backend}")

    if backend == "reference":
        wave6_dir = str(ROOT / "runs/wave6-cptc")
        if wave6_dir not in sys.path:
            sys.path.insert(0, wave6_dir)
        import cptc_lib as _C
        return _C.make_quantize_tiles(lut_by_k, stats=stats)

    # Validate upfront on CPU so bad LUTs fail fast.
    lut_f32_cpu: dict[int, torch.Tensor] = {}
    lut_f16_cpu: dict[int, torch.Tensor] = {}
    for K, lut in lut_by_k.items():
        verify_lut_fp16_exact(lut)
        k_int = int(K)
        lut_f32_cpu[k_int] = lut.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
        lut_f16_cpu[k_int] = lut_f32_cpu[k_int].half().contiguous()

    # Per-closure device cache (isolated per caller/closure!).
    dev_f16: dict[tuple[int, str], torch.Tensor] = {}
    dev_gptq_prep: dict[tuple[int, str], torch.Tensor] = {}

    def _get_dev_f16(K: int, device: torch.device) -> torch.Tensor:
        key = (K, str(device))
        if key not in dev_f16:
            dev_f16[key] = lut_f16_cpu[K].to(device=device).contiguous()
        return dev_f16[key]

    def _get_dev_gptq_prep(K: int, device: torch.device) -> torch.Tensor:
        key = (K, str(device))
        if key not in dev_gptq_prep:
            dev_gptq_prep[key] = _prepare_gptq_table(_get_dev_f16(K, device), K)
        return dev_gptq_prep[key]

    def qt(tiles: torch.Tensor, quant_args: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        K = int(quant_args["K"])
        if K not in lut_f32_cpu:
            raise KeyError(f"LUT not provided for K={K}; available={sorted(lut_f32_cpu)}")
        if tiles.ndim != 2:
            raise ValueError(f"Expected 2D tiles [N, L], got {tuple(tiles.shape)}")
        N, L = int(tiles.shape[0]), int(tiles.shape[1])
        x = tiles.contiguous() if tiles.dtype == torch.float32 else tiles.float().contiguous()
        if stats is not None:
            stats["calls"] = stats.get("calls", 0) + 1
            stats["tiles"] = stats.get("tiles", 0) + N
        if N == 0:
            return (
                torch.empty((0, L), dtype=torch.float32, device=x.device),
                torch.empty((0, L), dtype=torch.int16, device=x.device),
            )

        ext = _load_ext()

        # CPU path -> exact C++ CPU simulator
        if not x.is_cuda:
            if backend == "cptc_lut_fp32":
                return ext.cpu_viterbi_fp32_exact(x, lut_f32_cpu[K], K)
            if backend == "exl3_lut_fp16":
                opt = _select_exl3_optimized(K, exl3_mode)
                return ext.cpu_viterbi_exl3_fp16(x, lut_f16_cpu[K], K, opt)
            if backend == "gptq_native_fp32":
                return ext.cpu_viterbi_gptq_fp32(x, lut_f16_cpu[K], K)
            raise ValueError(f"Unsupported CPU backend: {backend}")

        # CUDA path -> Driver API fused kernels on PyTorch's active stream
        dev = x.device
        out_w = torch.empty((N, L), dtype=torch.float32, device=dev)
        out_i = torch.empty((N, L), dtype=torch.int16, device=dev)

        with torch.cuda.device(dev):
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)

            if backend == "exl3_lut_fp16":
                opt = _select_exl3_optimized(K, exl3_mode)
                tag = "exl3_opt" if opt else "exl3_gen"
                tc, te = _get_scratch(dev, K, L, tag)
                lut_h = _get_dev_f16(K, dev)
                ext.quantize_tiles_exl3_lut(x, out_w, out_i, tc, te, lut_h, K, opt, stream_ptr)
                return out_w, out_i

            if backend == "cptc_lut_fp32":
                tc, te = _get_scratch(dev, K, L, "fp32_exact")
                lut_h = _get_dev_f16(K, dev)
                ext.quantize_tiles_fp32_exact(x, out_w, out_i, tc, te, lut_h, K, stream_ptr)
                return out_w, out_i

            if backend == "gptq_native_fp32":
                if L not in (128, 256):
                    raise ValueError(f"gptq_native_fp32 requires L in (128, 256), got {L}")
                prep = _get_dev_gptq_prep(K, dev)
                lut_f32_dev = _get_dev_f16(K, dev).float()
                csz = _gptq_chunk_size(K, L, gptq_chunk_mode)
                back_buf, gcost_buf = _get_gptq_scratch(dev, K, L, csz)
                x_rev = x.flip(dims=[1]).contiguous()
                path_rev = torch.empty((N, L), dtype=torch.int32, device=dev)
                for start in range(0, N, csz):
                    end = min(N, start + csz)
                    cnt = end - start
                    ext.encode_gptq_cached(
                        x_rev[start:end],
                        prep,
                        path_rev[start:end],
                        back_buf[:cnt],
                        None if gcost_buf is None else gcost_buf[:cnt],
                        K,
                        stream_ptr,
                    )
                st = path_rev.flip(dims=[1]).long()
                out_i.copy_((st - ((st >= 32768).long() << 16)).to(torch.int16))
                out_w.copy_(lut_f32_dev[st])
                return out_w, out_i

        raise ValueError(f"Unknown backend: {backend}")

    return qt


@contextlib.contextmanager
def codebook_patch(q_mod: Any, fn):
    """Temporarily replace exllamav3 quantize_tiles* entry points with `fn`."""
    names = ("quantize_tiles", "quantize_tiles_multigpu", "quantize_tiles_multigpu_sync")
    saved = {k: getattr(q_mod, k) for k in names}
    try:
        for k in names:
            setattr(q_mod, k, fn)
        yield
    finally:
        for k, v in saved.items():
            setattr(q_mod, k, v)
