"""Wave 7 codec engine: one quantizer front end for both arms' codebooks with identical FP32 search arithmetic.

Adapted from runs/wave6b2-cptc/w6b2_arms.py (Arms: guarded closures, process lock, backend counters, identity-checked
restoration) and tools/ergoq_stream.py (QuantEngine.args/hdata/one/batch). Neither original is modified.

  codebook  "mul1"            exllamav3 mul1 values (Arm A, C)
            "cptc-e2m5-q6-l16" CPTC E2M5 Q6 L16 values (Arm B)
  backend   "fp32"   Gemini cptc_viterbi_ext "cptc_lut_fp32" (bit-exact FP32 Viterbi), the Wave 7 search for every arm
            "prod"   production exllamav3 mul1 FP16 kernel (mul1 only; diagnostic, never used for a Wave 7 arm)

Every encode is counted; `one`/`batch` raise unless exactly the intended kernel ran. Reconstruction for calibration
propagation, reports and evaluation always decodes the stored states through the engine's own LUT (never a marker).
quant_args are identical across codebooks (incl. "mul1": True, which only selects the production kernel, patched out
here), so the only difference between A and B search is the LUT handed to the same kernel.
"""
from __future__ import annotations

import contextlib
import numbers
import sys
import threading
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "runs/wave6-cptc", ROOT / "runs/cptc-accel", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import codebooks as CB  # noqa: E402

FORMAT = "ergoq-w7"
FORMAT_VERSION = 1
CPTC_MAGIC = 0x43505443  # "CPTC"
QNAMES = ("quantize_tiles", "quantize_tiles_multigpu", "quantize_tiles_multigpu_sync")
GEMINI_ENTRY = ("quantize_tiles_fp32_exact", "quantize_tiles_exl3_lut", "encode_gptq_cached",
                "cpu_viterbi_fp32_exact", "cpu_viterbi_exl3_fp16", "cpu_viterbi_gptq_fp32")


class CodecError(RuntimeError):
    pass


def trellis_K(trellis: torch.Tensor) -> int:
    if trellis.ndim != 3 or trellis.shape[2] % 16:
        raise CodecError(f"bad trellis shape {tuple(trellis.shape)}")
    return int(trellis.shape[2] // 16)


def marker_for(codebook: str, K: int) -> dict[str, torch.Tensor]:
    if codebook == CB.MUL1_NAME:
        return {"mul1": torch.tensor(CB.MUL1_MULT, dtype=torch.uint32).view(torch.int32)}
    if codebook == CB.CPTC_NAME:
        tag = int(CB.table_sha256(K)[:8], 16)
        c0, c1 = CB.cptc_coeffs(K)
        vals = [CPTC_MAGIC, FORMAT_VERSION, K, (c0 << 16) | c1, tag]
        return {"cptc": torch.tensor([v - (1 << 32) if v >= (1 << 31) else v for v in vals], dtype=torch.int32)}
    raise CodecError(f"unknown codebook {codebook!r}")


def identify(ot: dict[str, torch.Tensor]) -> tuple[str, int]:
    """Codebook and K of one stored tensor from its own marker; rejects missing, contradictory or unknown tags."""
    if "trellis" not in ot or "suh" not in ot or "svh" not in ot:
        raise CodecError("tensor group lacks trellis/suh/svh")
    K = trellis_K(ot["trellis"])
    has_m, has_c = "mul1" in ot, "cptc" in ot
    unknown = set(ot) - {"trellis", "suh", "svh", "mul1", "cptc"}
    if unknown:
        raise CodecError(f"unknown codec fields {sorted(unknown)}")
    if has_m == has_c:
        raise CodecError("missing codec marker" if not has_m else "contradictory markers: both mul1 and cptc present")
    if has_m:
        m = ot["mul1"].reshape(-1)
        if m.numel() != 1 or (int(m.view(torch.int32)[0]) & 0xFFFFFFFF) != CB.MUL1_MULT:
            raise CodecError("mul1 marker has the wrong multiplier")
        return CB.MUL1_NAME, K
    c = ot["cptc"].reshape(-1).view(torch.int32).long() & 0xFFFFFFFF
    if c.numel() != 5 or int(c[0]) != CPTC_MAGIC:
        raise CodecError("cptc marker malformed")
    if int(c[1]) != FORMAT_VERSION:
        raise CodecError(f"unknown cptc marker version {int(c[1])}")
    if int(c[2]) != K:
        raise CodecError(f"cptc marker K={int(c[2])} contradicts trellis K={K}")
    c0, c1 = CB.cptc_coeffs(K)
    if int(c[3]) != ((c0 << 16) | c1) or int(c[4]) != int(CB.table_sha256(K)[:8], 16):
        raise CodecError("cptc marker coefficients/table digest do not match the registered CPTC E2M5 Q6 L16 table")
    return CB.CPTC_NAME, K


DECODE_VERSION = "exact-dyadic-fp64-v1"
_S128: dict = {}


def sylvester128(dev) -> torch.Tensor:
    """Integer +-1 Sylvester matrix (same ordering as exl3_mul1._h128 * sqrt(128)), float64."""
    key = str(dev)
    if key not in _S128:
        import numpy as np
        h = np.ones((1, 1))
        while h.shape[0] < 128:
            h = np.block([[h, h], [h, -h]])
        _S128[key] = torch.from_numpy(h.astype(np.float64)).to(dev)
    return _S128[key]


def reconstruct(ot: dict[str, torch.Tensor], lut: torch.Tensor, device=None, out_dtype=torch.float32, row_chunk: int = 1024) -> torch.Tensor:
    """Canonical Wave 7 decode (DECODE_VERSION): W = ((S T S) / 128) * suh[:,None] * svh[None], T = lut[states].

    LUT entries are FP16-representable dyadics and S is the integer +-1 Sylvester matrix, so S T S is computed EXACTLY in
    float64 regardless of summation order or BLAS; /128 is exact; the two scale products are applied in this fixed order
    (one IEEE rounding at most), then float64 -> float32 (RNE) -> out_dtype. The portable numpy reader implements the
    identical sequence, so decoded weights are bit-identical across GPU, CPU and builder paths."""
    import cptc_lib as C
    import exl3_mul1 as LAB
    tr = ot["trellis"]
    dev = torch.device(device) if device is not None else tr.device
    k16, n16, _ = tr.shape
    k, n = k16 * 16, n16 * 16
    if k % 128 or n % 128:
        raise CodecError(f"shape {k}x{n} not a multiple of 128")
    lut_d = lut.to(dev, torch.float64)
    perm = LAB._tile_perm(dev)
    S = sylvester128(dev)
    suh = ot["suh"].to(dev).to(torch.float64)
    svh = ot["svh"].to(dev).to(torch.float64)
    if suh.numel() != k or svh.numel() != n:
        raise CodecError(f"scale shapes {suh.numel()}/{svh.numel()} do not match weight {k}x{n}")
    out = torch.empty((k, n), dtype=out_dtype, device=dev)
    rc = max(128, (row_chunk // 128) * 128)
    for r0 in range(0, k, rc):
        r1 = min(k, r0 + rc)
        st = C.decode_states_exl3(tr[r0 // 16:r1 // 16].to(dev))
        W = lut_d[st][:, perm].view((r1 - r0) // 16, n16, 16, 16).permute(0, 2, 1, 3).reshape(r1 - r0, n)
        del st
        A = torch.matmul(S, W.view((r1 - r0) // 128, 128, n)).view(r1 - r0, n)
        del W
        A = torch.matmul(A.view(r1 - r0, n // 128, 128), S).view(r1 - r0, n)
        A.div_(128.0).mul_(suh[r0:r1, None]).mul_(svh[None])
        out[r0:r1] = A.to(torch.float32).to(out_dtype)
        del A
    return out


class CodecEngine:
    """Drop-in for ergoq_stream.QuantEngine with an explicit codebook and backend."""

    def __init__(self, q_mod: Any, codebook: str, backend: str, device: torch.device, rates: tuple[int, ...], debug_dir: str):
        if codebook not in (CB.MUL1_NAME, CB.CPTC_NAME):
            raise CodecError(f"unknown codebook {codebook!r}")
        if backend not in ("fp32", "prod"):
            raise CodecError(f"unknown backend {backend!r}")
        if backend == "prod" and codebook != CB.MUL1_NAME:
            raise CodecError("the production kernel only implements mul1; refusing to substitute it for CPTC")
        bad = [K for K in rates if isinstance(K, bool) or not isinstance(K, numbers.Integral) or K not in CB.SUPPORTED_K]
        if bad:
            raise CodecError(f"unsupported rates {bad}")
        self.q, self.codebook, self.backend, self.dev = q_mod, codebook, backend, device
        self.rates = tuple(sorted(set(int(K) for K in rates)))
        self.debug_dir = debug_dir
        self.lock = threading.Lock()
        self.originals = {k: getattr(q_mod, k) for k in QNAMES}
        self.counter = {"prod_ext_quantize_tiles": 0, "stream_switch_syncs": 0, "q_fallback_tensors": 0, **{f"gemini_{n}": 0 for n in GEMINI_ENTRY}}
        self.q_fallback_keys: list[str] = []  # C5 (w7r-20261221-02): tensors the quantizer silently switched to uncalibrated fallback
        self.guard_calls = {K: 0 for K in self.rates}
        self._last_stream = None
        self.luts = {K: CB.lut(codebook, K, "cpu") for K in self.rates}
        self.lut_sha = {K: CB.lut_sha256(v) for K, v in self.luts.items()}
        self._dev_luts = {K: v.to(device) for K, v in self.luts.items()}
        self.closures = {}
        self._gem_saved = {}
        if backend == "fp32":
            import cptc_accel as ACC
            for K in self.rates:
                self.closures[K] = self._guard(ACC.make_quantize_tiles({K: self.luts[K]}, stats=None, backend="cptc_lut_fp32"), K)
            ext = ACC.get_ext()
            self._gem_ext = ext
            for n in GEMINI_ENTRY:
                real = getattr(ext, n)
                if getattr(real, "_w7_counted", False):
                    raise CodecError("Gemini extension entry points are already wrapped by another engine")
                self._gem_saved[n] = real

                def make(n=n, real=real):
                    def w(*a, **k):
                        self.counter[f"gemini_{n}"] += 1
                        return real(*a, **k)
                    w._w7_counted = True
                    return w
                setattr(ext, n, make())
        self._prod_ext = q_mod.ext
        q_mod.ext = _CountingExt(q_mod.ext, self.counter)

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        self.q.ext = self._prod_ext
        for n, real in self._gem_saved.items():
            setattr(self._gem_ext, n, real)
        for k, v in self.originals.items():
            if getattr(self.q, k) is not v:
                setattr(self.q, k, v)

    def descriptor(self) -> dict:
        return {"format": FORMAT, "format_version": FORMAT_VERSION, "codebook": self.codebook,
                "search_backend": "cptc_viterbi_ext:cptc_lut_fp32" if self.backend == "fp32" else "exllamav3_ext.quantize_tiles(mul1,fp16)",
                "rates": {str(K): CB.descriptor(self.codebook, K) for K in self.rates},
                "layout": "exl3 tensor-core 16x16 tiles, int16 trellis (k/16, n/16, 16K)",
                "orientation": "exl3: s_t = ((s_{t-1} << K) | c_t) & 0xFFFF, tail-biting, value = LUT[s]",
                "transform": "W = diag(suh) H128 W~ H128 diag(svh), fp16 suh/svh",
                "reconstruction": "FP32 LUT decode (tools/wave7b/codec.reconstruct)"}

    # ------------------------------------------------------------------ guarded search
    def _guard(self, raw, K):
        def qt(tiles, quant_args):
            k = quant_args["K"]
            if isinstance(k, bool) or not isinstance(k, numbers.Integral):
                raise TypeError(f"K={k!r} is not an integer (rejected before any cast)")
            if int(k) != K:
                raise CodecError(f"closure for K={K} called with K={k}")
            if quant_args.get("devices") is not None and len(quant_args["devices"]) != 1:
                raise CodecError("single quantization device required")
            if not (tiles.is_cuda and tiles.ndim == 2 and tiles.shape[1] == 256):
                raise CodecError(f"expected CUDA [N, 256] tiles, got {tuple(tiles.shape)} on {tiles.device}")
            cur = torch.cuda.current_stream(tiles.device)
            allowed = (torch.cuda.default_stream(tiles.device), self.q.get_quant_stream(tiles.device))
            if cur not in allowed:
                raise CodecError("quantization must run on the default or the exllamav3 quant stream")
            if self._last_stream is not None and cur != self._last_stream:
                torch.cuda.synchronize(tiles.device)
                self.counter["stream_switch_syncs"] += 1
            self._last_stream = cur
            self.guard_calls[K] += 1
            return raw(tiles, quant_args)
        return qt

    @contextlib.contextmanager
    def patched(self, K: int):
        if K not in self.rates:
            raise CodecError(f"K={K} not among this engine's qualified rates {self.rates}")
        with self.lock:
            for k in QNAMES:
                if getattr(self.q, k) is not self.originals[k]:
                    raise CodecError(f"stale patch on {k}")
            try:
                if self.backend == "fp32":
                    for k in QNAMES:
                        setattr(self.q, k, self.closures[K])
                yield
            finally:
                for k, v in self.originals.items():
                    setattr(self.q, k, v)

    def snap(self) -> dict:
        return dict(self.counter, **{f"guard_{K}": v for K, v in self.guard_calls.items()})

    def _check(self, K: int, before: dict) -> None:
        after = self.snap()
        # q_fallback_tensors is reported via its own counter/log, never as a backend-dispatch error
        d = {k: after[k] - before[k] for k in after if after[k] - before[k] and k not in ("stream_switch_syncs", "q_fallback_tensors")}
        if self.backend == "prod":
            ok = d.get("prod_ext_quantize_tiles", 0) > 0 and not any(k.startswith(("gemini_", "guard_")) for k in d)
        else:
            g = f"guard_{K}"
            ok = (d.get("gemini_quantize_tiles_fp32_exact", 0) > 0 and d.get(g) == d["gemini_quantize_tiles_fp32_exact"]
                  and set(d) == {"gemini_quantize_tiles_fp32_exact", g})
        if not ok:
            raise CodecError(f"backend check failed ({self.codebook}/{self.backend} K={K}): {d}")

    # ------------------------------------------------------------------ QuantEngine-compatible API
    def args(self, K: int, key: str, seed: int) -> dict[str, Any]:
        if isinstance(K, bool) or not isinstance(K, numbers.Integral):
            raise TypeError(f"K={K!r} is not an integer")
        return {"seed": seed, "K": int(K), "devices": [self.dev], "device_ratios": None, "apply_out_scales": None,
                "debug_dir": self.debug_dir, "key": key, "mul1": True, "scaled_hessian": True}

    def hdata(self, H: torch.Tensor, count: float, key: str) -> dict[str, Any]:
        return {"H": H, "count": count, "finalized": False, "num_total": 0, "first_key": key,
                "inf_nan": torch.zeros(2, dtype=torch.long, device=self.dev), "device": self.dev}

    def _finalize(self, ot: dict[str, torch.Tensor], K: int) -> dict[str, torch.Tensor]:
        if trellis_K(ot["trellis"]) != K:
            raise CodecError(f"trellis K={trellis_K(ot['trellis'])} != requested {K}")
        out = {s: ot[s] for s in ("trellis", "suh", "svh")}
        mk = marker_for(self.codebook, K)
        out.update({k: v.to(ot["trellis"].device) for k, v in mk.items()})
        return out

    def note_fallback(self, hd: dict, key: str) -> bool:
        """C5: the exllamav3 quantizer sets H_data["q_fallback"] (zero count, tiny or non-finite Hessian diagonal) and then
        quantizes uncalibrated without failing. Count it and log a line that first_chunk_review's log scan catches."""
        if not hd.get("q_fallback"):
            return False
        self.counter["q_fallback_tensors"] += 1
        self.q_fallback_keys.append(str(key))
        print(f" !! q_fallback triggered on {key}", flush=True)
        return True

    def one(self, weight_in_out: torch.Tensor, H: torch.Tensor, count: float, K: int, key: str, seed: int, raw_quantize=None):
        before = self.snap()
        hd = self.hdata(H, count, key)
        with self.patched(K):
            fn = raw_quantize or self.q.quantize_exl3
            _, perr, ot = fn(weight_in_out.float().clone(), hd, self.args(K, key, seed), False)
        self._check(K, before)
        self.note_fallback(hd, key)
        return self._finalize(ot, K), (float(perr) if perr is not None else None)

    def batch(self, weights, Hs, counts, K: int, keys, seed: int):
        before = self.snap()
        hds = [self.hdata(H, c, k) for H, c, k in zip(Hs, counts, keys)]
        with self.patched(K):
            res = self.q.quantize_exl3_batch(list(weights), hds, [self.args(K, k, seed) for k in keys])
        self._check(K, before)
        for hd, k in zip(hds, keys):
            self.note_fallback(hd, k)
        return [self._finalize(r[1], K) for r in res], [float(r[0]) if r[0] is not None else None for r in res]

    def recon(self, ot: dict[str, torch.Tensor], k: int, n: int, out_dtype=torch.float32) -> torch.Tensor:
        cb, K = identify(ot)
        if cb != self.codebook:
            raise CodecError(f"engine {self.codebook} asked to reconstruct a {cb} tensor")
        w = reconstruct(ot, self._dev_luts[K], self.dev, out_dtype=out_dtype)
        if tuple(w.shape) != (k, n):
            raise CodecError(f"reconstructed {tuple(w.shape)} != expected {(k, n)}")
        return w


class _CountingExt:
    def __init__(self, real, counter):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_counter", counter)

    def __getattr__(self, name):
        attr = getattr(self._real, name)
        if name == "quantize_tiles":
            ctr = self._counter

            def wrapped(*a, **k):
                ctr["prod_ext_quantize_tiles"] += 1
                return attr(*a, **k)
            return wrapped
        return attr
