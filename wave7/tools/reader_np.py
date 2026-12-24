"""Portable Wave 7 reference reader (numpy + safetensors only; no torch, no CUDA, no exllamav3).

Decodes one quantized tensor group of an ergoq-w7-1 checkpoint (or a legacy ergoq-1 mul1 checkpoint) and validates its
codec marker. Decoding follows runs/wave6-cptc/reference/cptc_decode_cpu.py (extended to K = 1..6 and the versioned
marker). CPTC constants: GPTQModel adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4 gptqmodel/quantization/cptc.py
(Apache-2.0, (c) 2026 ModelCloud.ai); that notice must travel with any redistribution. Not Eidonix E2M1.

Tensor group (weight in (in, out) orientation, in % 128 == 0, out % 128 == 0):
    <name>.trellis  int16 [in/16, out/16, 16K]     256 K-bit symbols per 16x16 tile (EXL3 packing)
    <name>.suh      float16 [in]   <name>.svh float16 [out]
    exactly one marker:
    <name>.mul1     int32 scalar 0x83DCD12D                      -> exllamav3 mul1 codebook
    <name>.cptc     int32[5] = (0x43505443 'CPTC', version 1, K, c0<<16|c1, first 32 bits of SHA-256(table bytes))
W = diag(suh) . H128 . T . H128 . diag(svh); T[i] = LUT[16-bit window ending at bit (i+1)K, wrapping], un-permuted from
tensor-core order to row-major 16x16.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MUL1_MULT = 0x83DCD12D
CPTC_MAGIC = 0x43505443
FORMAT, FORMAT_VERSION = "ergoq-w7", 1
CPTC_NAME, MUL1_NAME = "cptc-e2m5-q6-l16", "mul1"
COEFFS_L16 = (0x909797AE, 0x7AE6C8B3, 0x7474AB1D, 0x6A7885CF, 0x1C043C01, 0x0AEED337, 0x9282A981)
GAUSS_Q6_L16 = (
    "eee5e9e9e9e6e1e0dbded7d7d6d5d4d5d1d1d0cfcececdcccdcac9c8c7c6c6c4c3c1c0beb7b5b4b0aeaba8a9a5a3a0a09f9c9897959591918e8d8b8a86818300",
    "fbf5f1eeeceae8e8e6e4e3e2e1e0dddcdad9d7d6d4d2d2d0cecdcccac9c8c7c5c4c3c2c0bfbcbab8b5b3b1afacaaa7a6a4a19e9d9b989693918e8d8a87858200",
    "fef8f3f0eeeceae8e7e6e5e3e2e1e0dfdddbd9d8d6d4d3d1d0cfcdcccac9c8c6c6c4c3c2c0bebcbab7b5b3b1aeacaaa7a5a3a09e9b999794928f8d8a88858200",
    "fefaf5f2efedebe9e8e6e5e4e3e2e1e0dedcdad8d7d5d4d2d1cfcecdcbcac9c7c6c5c4c2c1c0bdbbb8b6b4b1afacaaa8a5a3a09e9c999794928f8d8a88858200",
    "fef9f5f2efedebeae8e7e6e4e3e2e1e0dedddbd9d8d6d4d3d1d0cfcdcccac9c8c6c5c4c3c1c0bebbb9b6b4b2afadaaa8a6a3a19e9c9a979592908d8b88858300",
    "fefbf7f3f1eeecebe9e8e6e5e4e3e2e1dfdddcdad8d7d5d3d2d0cfcecccbc9c8c7c6c4c3c2c0bebcbab7b5b2b0adaba8a6a4a19f9c9a979592908d8b88858300",
)


class FormatError(ValueError):
    pass


def coeffs(K: int) -> tuple[int, int]:
    if not 1 <= K <= 6:
        raise FormatError(f"no CPTC coefficients for K={K}")
    p = COEFFS_L16[K - 1]
    return p >> 16, p & 0xFFFF


def e2m5(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.int64)
    e, m = (b >> 5) & 3, b & 31
    v = np.where(e == 0, m, (32 + m) << np.maximum(e - 1, 0)) / 32.0
    return np.where(b >= 128, -v, v)


_LUT: dict = {}


def lut(codebook: str, K: int) -> np.ndarray:
    key = (codebook, K)
    if key in _LUT:
        return _LUT[key]
    s = np.arange(65536, dtype=np.int64)
    if codebook == MUL1_NAME:
        x = (s * MUL1_MULT) & 0xFFFFFFFF
        t = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
        kinv = float(np.array([0x1EEE], np.uint16).view(np.float16)[0])
        kbias = float(np.array([0xC931], np.uint16).view(np.float16)[0])
        v = ((1024.0 + t) * kinv + kbias).astype(np.float16).astype(np.float32)
    elif codebook == CPTC_NAME:
        c0, c1 = coeffs(K)
        tab = e2m5(np.frombuffer(bytes.fromhex(GAUSS_Q6_L16[K - 1]), np.uint8))
        i = (((s * c0) & 0xFFFF) >> 10) + (((s * c1) & 0xFFFF) >> 10)
        v = (np.where(i < 64, tab[np.minimum(i, 63)], -tab[np.clip(126 - i, 0, 63)]) / 2.0).astype(np.float32)
    else:
        raise FormatError(f"unknown codebook {codebook!r}")
    _LUT[key] = v
    return v


def table_tag(K: int) -> int:
    return int(hashlib.sha256(bytes.fromhex(GAUSS_Q6_L16[K - 1])).hexdigest()[:8], 16)


def identify(grp: dict[str, np.ndarray]) -> tuple[str, int]:
    for s in ("trellis", "suh", "svh"):
        if s not in grp:
            raise FormatError(f"tensor group lacks {s}")
    tr = grp["trellis"]
    if tr.ndim != 3 or tr.shape[2] % 16 or tr.dtype != np.int16:
        raise FormatError(f"bad trellis {tr.dtype} {tr.shape}")
    K = tr.shape[2] // 16
    unknown = set(grp) - {"trellis", "suh", "svh", "mul1", "cptc"}
    if unknown:
        raise FormatError(f"unknown codec fields {sorted(unknown)}")
    has_m, has_c = "mul1" in grp, "cptc" in grp
    if has_m == has_c:
        raise FormatError("missing codec marker" if not has_m else "contradictory markers (mul1 and cptc)")
    if has_m:
        m = np.asarray(grp["mul1"]).reshape(-1).view(np.uint32) if grp["mul1"].dtype == np.int32 else np.asarray(grp["mul1"]).reshape(-1)
        if m.size != 1 or int(m[0]) & 0xFFFFFFFF != MUL1_MULT:
            raise FormatError("mul1 marker has the wrong multiplier")
        return MUL1_NAME, K
    c = np.asarray(grp["cptc"]).reshape(-1).astype(np.int64) & 0xFFFFFFFF
    if c.size != 5 or int(c[0]) != CPTC_MAGIC:
        raise FormatError("cptc marker malformed")
    if int(c[1]) != FORMAT_VERSION:
        raise FormatError(f"unknown cptc marker version {int(c[1])}")
    if int(c[2]) != K:
        raise FormatError(f"cptc marker K={int(c[2])} contradicts trellis K={K}")
    c0, c1 = coeffs(K)
    if int(c[3]) != ((c0 << 16) | c1) or int(c[4]) != table_tag(K):
        raise FormatError("cptc marker coefficients/table digest are not the registered CPTC E2M5 Q6 L16 table")
    return CPTC_NAME, K


def tile_perm() -> np.ndarray:
    perm = np.empty(256, np.int64)
    for lane in range(32):
        for j in range(8):
            k = 2 * (lane & 3) + (0, 1, 8, 9)[j & 3]
            n = 2 * ((lane >> 3) + (4 if j >= 4 else 0)) + ((lane >> 2) & 1)
            perm[k * 16 + n] = lane * 8 + j
    return perm


def states(trellis: np.ndarray) -> np.ndarray:
    k16, n16, words = trellis.shape
    K = words // 16
    u16 = trellis.reshape(-1, words).astype(np.int64) & 0xFFFF
    u32 = (u16[:, 1::2] << 16) | u16[:, 0::2]
    nbits, nwords = 256 * K, 8 * K
    b0 = (np.arange(256) * K + K - 16 + nbits) % nbits
    j = b0 >> 5
    combo = (u32[:, j] << 32) | u32[:, (j + 1) % nwords]
    return (combo >> (48 - (b0 & 31))) & 0xFFFF


def hadamard128() -> np.ndarray:
    h = np.ones((1, 1))
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


def decode(grp: dict[str, np.ndarray], expect_codebook: str | None = None) -> np.ndarray:
    cb, K = identify(grp)
    if expect_codebook is not None and cb != expect_codebook:
        raise FormatError(f"tensor codebook {cb} != expected {expect_codebook}")
    tr, suh, svh = grp["trellis"], grp["suh"], grp["svh"]
    k16, n16, _ = tr.shape
    k, n = 16 * k16, 16 * n16
    if suh.shape != (k,) or svh.shape != (n,):
        raise FormatError(f"scale shapes {suh.shape}/{svh.shape} do not match {k}x{n}")
    if not (np.isfinite(suh.astype(np.float32)).all() and np.isfinite(svh.astype(np.float32)).all()):
        raise FormatError("non-finite scales")
    # Canonical decode (exact-dyadic-fp64-v1): S T S exact in float64 (integer Sylvester S, dyadic LUT entries), /128
    # exact, then * suh then * svh in this order, float64 -> float32 round-to-nearest-even. Bit-identical to codec.reconstruct.
    T = lut(cb, K)[states(tr)][:, tile_perm()].reshape(k16, n16, 16, 16).transpose(0, 2, 1, 3).reshape(k, n).astype(np.float64)
    S = sylvester128()
    A = np.matmul(S, T.reshape(k // 128, 128, n)).reshape(k, n)
    A = np.matmul(A.reshape(k, n // 128, 128), S).reshape(k, n)
    A = A / 128.0
    A = A * suh.astype(np.float64)[:, None]
    A = A * svh.astype(np.float64)[None]
    return A.astype(np.float32)


DECODE_VERSION = "exact-dyadic-fp64-v1"


def sylvester128() -> np.ndarray:
    h = np.ones((1, 1))
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h.astype(np.float64)


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bit patterns (uint16), IEEE round-to-nearest-even (NaN preserved), portable."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    nan = np.isnan(x)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    r[nan] = 0x7FC0
    return r


def read_group(sf, name: str) -> dict[str, np.ndarray]:
    keys = set(sf.keys())
    return {s: sf.get_tensor(f"{name}.{s}") for s in ("trellis", "suh", "svh", "mul1", "cptc") if f"{name}.{s}" in keys}


def checkpoint_codec(ckpt: Path) -> dict:
    """Declared codec of a checkpoint directory (config.json + codec.json must agree)."""
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config", {})
    if qc.get("layout") != f"{FORMAT}-{FORMAT_VERSION}":
        raise FormatError(f"layout {qc.get('layout')!r} is not {FORMAT}-{FORMAT_VERSION}")
    cj = json.loads((ckpt / "codec.json").read_text(encoding="utf-8"))
    if cj != qc.get("codec") or cj.get("codebook") != qc.get("codebook"):
        raise FormatError("codec.json disagrees with config.json")
    for K, d in cj["rates"].items():
        K = int(K)
        if cj["codebook"] == CPTC_NAME:
            c0, c1 = coeffs(K)
            if d.get("coeffs") != [c0, c1] or d.get("table_hex") != GAUSS_Q6_L16[K - 1]:
                raise FormatError(f"codec.json K={K} table/coefficients differ from the registered CPTC table")
        elif d.get("mult") != MUL1_MULT:
            raise FormatError("codec.json mul1 multiplier wrong")
        lsha = hashlib.sha256(lut(cj["codebook"], K).tobytes()).hexdigest()
        if d.get("lut_sha256") != lsha:
            raise FormatError(f"codec.json K={K} LUT digest mismatch")
    return {"codebook": qc["codebook"], "arm": qc.get("arm"), "manifest": qc.get("arm_manifest_sha256"), "qc": qc}
