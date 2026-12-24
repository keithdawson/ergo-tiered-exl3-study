"""Wave 7 trellis codebooks (mul1 and CPTC E2M5 Q6 L16) for K = 1..6, with an independent pure-Python oracle.

CPTC constants are copied (unchanged) from runs/wave6-cptc/cptc_lib.py, which copied them from ModelCloud GPTQModel
gptqmodel/quantization/cptc.py at commit adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4 (SPDX-FileCopyrightText: 2026
ModelCloud.ai; SPDX-License-Identifier: Apache-2.0), following arXiv:2611.22019. Not Eidonix E2M1; no compatibility claim.
The mul1 LUT is taken from tools/ergo_pipeline_v2/exl3_mul1.py (the lab's decoder for production exllamav3 mul1 states).

State convention (EXL3): s_t = ((s_{t-1} << K) | c_t) & 0xFFFF; a state's value is LUT[s & 0xFFFF].
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/ergo_pipeline_v2"))
import exl3_mul1 as LAB  # noqa: E402

CPTC_NAME = "cptc-e2m5-q6-l16"
MUL1_NAME = "mul1"
MUL1_MULT = 0x83DCD12D
L_BITS, Q_BITS = 16, 6
SHIFT = 16 - Q_BITS
TABLE_STORAGE_SCALE = 2.0
CPTC_REFERENCE = "GPTQModel adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4 gptqmodel/quantization/cptc.py (Apache-2.0)"
COEFFS_L16 = (0x909797AE, 0x7AE6C8B3, 0x7474AB1D, 0x6A7885CF, 0x1C043C01, 0x0AEED337, 0x9282A981)
GAUSS_Q6_L16 = (
    "eee5e9e9e9e6e1e0dbded7d7d6d5d4d5d1d1d0cfcececdcccdcac9c8c7c6c6c4c3c1c0beb7b5b4b0aeaba8a9a5a3a0a09f9c9897959591918e8d8b8a86818300",
    "fbf5f1eeeceae8e8e6e4e3e2e1e0dddcdad9d7d6d4d2d2d0cecdcccac9c8c7c5c4c3c2c0bfbcbab8b5b3b1afacaaa7a6a4a19e9d9b989693918e8d8a87858200",
    "fef8f3f0eeeceae8e7e6e5e3e2e1e0dfdddbd9d8d6d4d3d1d0cfcdcccac9c8c6c6c4c3c2c0bebcbab7b5b3b1aeacaaa7a5a3a09e9b999794928f8d8a88858200",
    "fefaf5f2efedebe9e8e6e5e4e3e2e1e0dedcdad8d7d5d4d2d1cfcecdcbcac9c7c6c5c4c2c1c0bdbbb8b6b4b1afacaaa8a5a3a09e9c999794928f8d8a88858200",
    "fef9f5f2efedebeae8e7e6e4e3e2e1e0dedddbd9d8d6d4d3d1d0cfcdcccac9c8c6c5c4c3c1c0bebbb9b6b4b2afadaaa8a6a3a19e9c9a979592908d8b88858300",
    "fefbf7f3f1eeecebe9e8e6e5e4e3e2e1dfdddcdad8d7d5d3d2d0cfcecccbc9c8c7c6c4c3c2c0bebcbab7b5b2b0adaba8a6a4a19f9c9a979592908d8b88858300",
)
SUPPORTED_K = (1, 2, 3, 4, 5, 6)


def cptc_coeffs(K: int) -> tuple[int, int]:
    if K not in SUPPORTED_K:
        raise ValueError(f"CPTC has no coefficient row for K={K}")
    pair = COEFFS_L16[K - 1]
    return pair >> 16, pair & 0xFFFF


def cptc_table_hex(K: int) -> str:
    if K not in SUPPORTED_K:
        raise ValueError(f"CPTC has no table for K={K}")
    return GAUSS_Q6_L16[K - 1]


def decode_e2m5(codes: np.ndarray) -> np.ndarray:
    c = codes.astype(np.int64)
    e, m = (c >> 5) & 3, c & 31
    units = np.where(e == 0, m, (32 + m) << np.maximum(e - 1, 0))
    v = units / 32.0
    v = np.where((c & 127) == 127, np.nan, v)
    return np.where(c >= 128, -v, v)


def cptc_lut_np(K: int) -> np.ndarray:
    c0, c1 = cptc_coeffs(K)
    tab = decode_e2m5(np.frombuffer(bytes.fromhex(cptc_table_hex(K)), dtype=np.uint8))
    s = np.arange(65536, dtype=np.int64)
    i = (((s * c0) & 0xFFFF) >> SHIFT) + (((s * c1) & 0xFFFF) >> SHIFT)
    mir = i >= 64
    v = np.where(mir, -tab[np.where(mir, 126 - i, 0)], tab[np.where(mir, 0, i)])
    return (v / TABLE_STORAGE_SCALE).astype(np.float32)


def cptc_lut_oracle(K: int) -> list[float]:
    """Independent pure-Python integer oracle, one state at a time (explicit E2M5 bit fields)."""
    c0, c1 = cptc_coeffs(K)
    codes = bytes.fromhex(cptc_table_hex(K))

    def e2m5(b: int) -> float:
        sign = -1.0 if b & 0x80 else 1.0
        exp, man = (b >> 5) & 0b11, b & 0b11111
        if (b & 0x7F) == 0x7F:
            return float("nan")
        return sign * (man / 32.0 if exp == 0 else (1.0 + man / 32.0) * (2.0 ** (exp - 1)))
    out = []
    for s in range(65536):
        i = ((s * c0) % 65536) // 1024 + ((s * c1) % 65536) // 1024
        out.append((e2m5(codes[i]) if i < 64 else -e2m5(codes[126 - i])) / TABLE_STORAGE_SCALE)
    return out


def mul1_lut_np() -> np.ndarray:
    return LAB._mul1_lut(torch.device("cpu")).float().numpy()


def mul1_lut_oracle() -> list[float]:
    """Independent pure-Python oracle for exllamav3's procedural mul1 codebook (state -> value)."""
    import struct

    def h2f(bits: int) -> float:
        return struct.unpack("<e", struct.pack("<H", bits))[0]

    k_inv, k_bias = h2f(0x1EEE), h2f(0xC931)
    out = []
    for s in range(65536):
        x = (s * MUL1_MULT) % (1 << 32)
        b = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
        v = (1024.0 + b) * k_inv + k_bias                      # float64, then one IEEE half round-to-nearest-even
        out.append(struct.unpack("<e", struct.pack("<e", v))[0])
    return out


def lut(codebook: str, K: int, device="cpu") -> torch.Tensor:
    if codebook == CPTC_NAME:
        return torch.from_numpy(cptc_lut_np(K)).to(device)
    if codebook == MUL1_NAME:
        if K not in SUPPORTED_K:
            raise ValueError(f"unsupported K={K}")
        return torch.from_numpy(mul1_lut_np()).to(device)
    raise ValueError(f"unknown codebook {codebook!r}")


def table_sha256(K: int) -> str:
    return hashlib.sha256(bytes.fromhex(cptc_table_hex(K))).hexdigest()


def descriptor(codebook: str, K: int) -> dict:
    """Versioned per-rate codec descriptor (what a reader must match exactly)."""
    if codebook == MUL1_NAME:
        return {"codebook": MUL1_NAME, "K": int(K), "mult": MUL1_MULT, "lut_sha256": lut_sha256(lut(MUL1_NAME, K))}
    if codebook == CPTC_NAME:
        c0, c1 = cptc_coeffs(K)
        return {"codebook": CPTC_NAME, "K": int(K), "coeffs": [c0, c1], "table_hex": cptc_table_hex(K), "table_sha256": table_sha256(K),
                "table_format": "e2m5-q6-mirrored-127", "table_storage_scale": TABLE_STORAGE_SCALE, "l_bits": L_BITS, "q_bits": Q_BITS,
                "lut_sha256": lut_sha256(lut(CPTC_NAME, K)), "reference": CPTC_REFERENCE}
    raise ValueError(f"unknown codebook {codebook!r}")


def lut_sha256(t: torch.Tensor | np.ndarray) -> str:
    a = t.detach().float().cpu().contiguous().numpy() if isinstance(t, torch.Tensor) else np.ascontiguousarray(t, dtype=np.float32)
    return hashlib.sha256(a.tobytes()).hexdigest()
