"""Study-only CPTC (Computed Permutation Trellis Coding) codebook and encoder for the Ergo mul1 comparison.

Reference: ModelCloud GPTQModel, gptqmodel/quantization/cptc.py at commit adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4
(SPDX-FileCopyrightText: 2026 ModelCloud.ai; SPDX-License-Identifier: Apache-2.0), itself following arXiv:2611.22019.
The constants below (the L=16 coefficient row and the default Q=6, L=16 Gaussian E2M5 tables) are copied from that
file; everything else here is an independent re-implementation. This is NOT Eidonix's E2M1 format and makes no
compatibility claim with it.

Codebook "cptc-e2m5-q6-l16-k{K}": 16-bit trellis state s ->
    i = ((s*c0 & 0xFFFF) >> 10) + ((s*c1 & 0xFFFF) >> 10)          (0..126)
    value = table[i] if i < 64 else -table[126 - i]                (mirrored 64-entry E2M5 table)
    value /= 2.0                                                    (table storage scale; nominal N(0,1) tiles)
State convention: EXL3's (new K bits shift in at the low end: s_t = ((s_{t-1} << K) | c_t) & 0xFFFF), so the existing
EXL3 packer, tile permutation, Hadamard transforms, scales and LDLQ feedback are reused unchanged. GPTQModel shifts new
bits in at the top; check_tiles.py and test_gptq_orientation show the two are the same code read in reverse order.
"""
from __future__ import annotations

import math

import numpy as np
import torch

L_BITS = 16
Q_BITS = 6
SHIFT = 16 - Q_BITS
TABLE_STORAGE_SCALE = 2.0
REFERENCE = "GPTQModel adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4 gptqmodel/quantization/cptc.py (Apache-2.0)"
# _TRELLIS_COEFFS[16 - 7] in the reference: one (hi16, lo16) pair per rate K = 1..6, then the unified pair.
COEFFS_L16 = (0x909797AE, 0x7AE6C8B3, 0x7474AB1D, 0x6A7885CF, 0x1C043C01, 0x0AEED337, 0x9282A981)
# _GAUSSIAN_Q6_L16 in the reference, rates K = 1..6 (E2M5 codes, 64 per rate).
GAUSS_Q6_L16 = (
    "eee5e9e9e9e6e1e0dbded7d7d6d5d4d5d1d1d0cfcececdcccdcac9c8c7c6c6c4c3c1c0beb7b5b4b0aeaba8a9a5a3a0a09f9c9897959591918e8d8b8a86818300",
    "fbf5f1eeeceae8e8e6e4e3e2e1e0dddcdad9d7d6d4d2d2d0cecdcccac9c8c7c5c4c3c2c0bfbcbab8b5b3b1afacaaa7a6a4a19e9d9b989693918e8d8a87858200",
    "fef8f3f0eeeceae8e7e6e5e3e2e1e0dfdddbd9d8d6d4d3d1d0cfcdcccac9c8c6c6c4c3c2c0bebcbab7b5b3b1aeacaaa7a5a3a09e9b999794928f8d8a88858200",
    "fefaf5f2efedebe9e8e6e5e4e3e2e1e0dedcdad8d7d5d4d2d1cfcecdcbcac9c7c6c5c4c2c1c0bdbbb8b6b4b1afacaaa8a5a3a09e9c999794928f8d8a88858200",
    "fef9f5f2efedebeae8e7e6e4e3e2e1e0dedddbd9d8d6d4d3d1d0cfcdcccac9c8c6c5c4c3c1c0bebbb9b6b4b2afadaaa8a6a3a19e9c9a979592908d8b88858300",
    "fefbf7f3f1eeecebe9e8e6e5e4e3e2e1dfdddcdad8d7d5d3d2d0cfcecccbc9c8c7c6c4c3c2c0bebcbab7b5b2b0adaba8a6a4a19f9c9a979592908d8b88858300",
)


def coeffs(K: int) -> tuple[int, int]:
    pair = COEFFS_L16[K - 1]
    return pair >> 16, pair & 0xFFFF


def decode_e2m5(codes: np.ndarray) -> np.ndarray:
    """E2M5: sign bit 7, exponent bits 5-6, mantissa bits 0-4. Units of 1/32: subnormal m; normal (32+m)*2^(e-1)."""
    c = codes.astype(np.int64)
    e, m = (c >> 5) & 3, c & 31
    units = np.where(e == 0, m, (32 + m) << np.maximum(e - 1, 0))
    v = units / 32.0
    v = np.where((c & 127) == 127, np.nan, v)
    return np.where(c >= 128, -v, v)


def table_codes(K: int) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(GAUSS_Q6_L16[K - 1]), dtype=np.uint8).copy()


def state_index(s: np.ndarray, K: int) -> np.ndarray:
    c0, c1 = coeffs(K)
    s = s.astype(np.int64)
    return (((s * c0) & 0xFFFF) >> SHIFT) + (((s * c1) & 0xFFFF) >> SHIFT)


def cptc_lut(K: int, device="cpu") -> torch.Tensor:
    """65,536-entry decoded codebook (float32), in nominal N(0,1) units."""
    tab = decode_e2m5(table_codes(K))
    i = state_index(np.arange(65536), K)
    mir = i >= 64
    v = np.where(mir, -tab[np.where(mir, 126 - i, 0)], tab[np.where(mir, 0, i)])
    return torch.from_numpy((v / TABLE_STORAGE_SCALE).astype(np.float32)).to(device)


def cptc_lut_oracle(K: int) -> list[float]:
    """Independent pure-Python oracle (integer arithmetic, explicit E2M5 bit fields), one state at a time."""
    c0, c1 = coeffs(K)
    codes = bytes.fromhex(GAUSS_Q6_L16[K - 1])

    def e2m5(b: int) -> float:
        sign = -1.0 if b & 0x80 else 1.0
        exp, man = (b >> 5) & 0b11, b & 0b11111
        if (b & 0x7F) == 0x7F:
            return float("nan")
        mag = man / 32.0 if exp == 0 else (1.0 + man / 32.0) * (2.0 ** (exp - 1))
        return sign * mag
    out = []
    for s in range(65536):
        a = ((s * c0) % 65536) // 1024
        b = ((s * c1) % 65536) // 1024
        i = a + b
        val = e2m5(codes[i]) if i < 64 else -e2m5(codes[126 - i])
        out.append(val / TABLE_STORAGE_SCALE)
    return out


def mul1_lut(device="cpu") -> torch.Tensor:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ergo_pipeline_v2"))
    import exl3_mul1 as lab
    return lab._mul1_lut(torch.device(device)).float()


# ---------------------------------------------------------------- tail-biting Viterbi, EXL3 state convention
def _viterbi(x: torch.Tensor, lut: torch.Tensor, K: int, init_hi: torch.Tensor | None, keep_from: int):
    """x [N, T]. If init_hi is given, s_0 >> K == init_hi and the path must end in a state whose low 16-K bits == init_hi.
    Returns (path [N, T] int64 states, or None) and, without init_hi, the state at every position >= keep_from."""
    N, T = x.shape
    nlo, nhi = 1 << (16 - K), 1 << K
    dev = x.device
    cost = (x[:, :1] - lut[None]).square_()
    if init_hi is not None:
        allowed = (torch.arange(65536, device=dev)[None] >> K) == init_hi[:, None]
        cost.masked_fill_(~allowed, float("inf"))
    back = torch.empty((T, N, nlo), dtype=torch.uint8, device=dev)
    for t in range(1, T):
        # predecessor p of s has low 16-K bits = s >> K; its high K bits h are free
        best, arg = cost.view(N, nhi, nlo).min(dim=1)              # [N, nlo]
        back[t] = arg.to(torch.uint8)
        cost = (x[:, t:t + 1] - lut[None]).square_().view(N, nlo, nhi).add_(best[:, :, None]).view(N, 65536)
    if init_hi is not None:
        endok = (torch.arange(65536, device=dev)[None] & (nlo - 1)) == init_hi[:, None]
        cost.masked_fill_(~endok, float("inf"))
    s = cost.argmin(dim=1)
    path = torch.empty((N, T), dtype=torch.int64, device=dev)
    rows = torch.arange(N, device=dev)
    for t in range(T - 1, -1, -1):
        path[:, t] = s
        if t == 0:
            break
        h = back[t, rows, s >> K].long()
        s = (h << (16 - K)) | (s >> K)
    return path


def encode_tiles(x: torch.Tensor, lut: torch.Tensor, K: int, chunk: int = 512) -> torch.Tensor:
    """Two-pass tail-biting search (as in the reference): pass 1 on the half-rotated tile fixes the seam's shared
    16-K bits; pass 2 is constrained to start and end consistently with them. Returns states [N, T] int64."""
    out = []
    T = x.shape[1]
    for xc in x.split(chunk):
        xc = xc.float()
        rolled = torch.roll(xc, T // 2, dims=1)                    # original position T-1 lands at T//2 - 1
        p1 = _viterbi(rolled, lut, K, None, 0)
        seam = p1[:, T // 2 - 1]                                   # state at original position T-1
        init_hi = seam & ((1 << (16 - K)) - 1)                     # s_0 >> K must equal s_{T-1}'s low 16-K bits
        out.append(_viterbi(xc, lut, K, init_hi, 0))
    return torch.cat(out)


def check_tailbiting(states: torch.Tensor, K: int) -> bool:
    """Every consecutive pair (including T-1 -> 0) is a valid shift-K transition."""
    nxt = torch.roll(states, -1, dims=1)
    return bool((((states << K) & 0xFFFF) >> K == nxt >> K).all())


def make_quantize_tiles(lut_by_k: dict[int, torch.Tensor], stats: dict | None = None):
    """Drop-in for exllamav3 quantize_tiles / quantize_tiles_multigpu: (tiles [N,256] fp32, quant_args) ->
    (reconstructed tiles fp32, states int16), same layout contract as the extension kernel."""
    def qt(tiles, quant_args):
        K = int(quant_args["K"])
        lut = lut_by_k[K].to(tiles.device)
        st = encode_tiles(tiles, lut, K)
        if stats is not None:
            stats["calls"] = stats.get("calls", 0) + 1
            stats["tiles"] = stats.get("tiles", 0) + tiles.shape[0]
        idx = (st - ((st >= 32768).long() << 16)).to(torch.int16)
        return lut[st], idx
    return qt


# ---------------------------------------------------------------- GPTQModel-convention packing (orientation test)
def gptq_pack(states: np.ndarray, K: int) -> np.ndarray:
    """Low K bits of each state, little-endian, 256 states -> 32*K bytes per block."""
    T = states.shape[-1]
    bits = np.zeros(states.shape[:-1] + (T * K,), np.uint8)
    for b in range(K):
        bits[..., b::K] = (states >> b) & 1
    return np.packbits(bits.reshape(*states.shape[:-1], -1, 8)[..., ::-1], axis=-1).squeeze(-1).astype(np.uint8)


def gptq_unpack(packed: np.ndarray, K: int, T: int = 256) -> np.ndarray:
    """16-bit little-endian windows starting at bit t*K, wrapping within the block (reference Algorithm 2)."""
    nb = T * K // 8
    pos = np.arange(T) * K
    byte, sh = pos // 8, pos % 8
    w = packed[..., byte].astype(np.int64) | (packed[..., (byte + 1) % nb].astype(np.int64) << 8) | (packed[..., (byte + 2) % nb].astype(np.int64) << 16)
    return (w >> sh) & 0xFFFF


# ---------------------------------------------------------------- decode EXL3-packed states with any codebook
def decode_states_exl3(trellis: torch.Tensor) -> torch.Tensor:
    """trellis int16 [k16, n16, 16K] -> states [k16*n16, 256] in stored (tensor-core) order, using the lab window code."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ergo_pipeline_v2"))
    import exl3_mul1 as lab
    k16, n16, words = trellis.shape
    bits = words // 16
    u16 = trellis.reshape(-1, words).to(torch.int64) & 0xFFFF
    u32 = (u16[:, 1::2] << 16) | u16[:, 0::2]
    j0, j1, sh = lab._window(bits, trellis.device)
    return torch.bitwise_right_shift((u32[:, j0] << 32) | u32[:, j1], sh) & 0xFFFF


def reconstruct_lut(trellis, suh, svh, lut: torch.Tensor) -> torch.Tensor:
    """Effective (in, out) FP32 weight: diag(suh) H W~ H diag(svh), W~ decoded through `lut` (lab conventions)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ergo_pipeline_v2"))
    import exl3_mul1 as lab
    k16, n16, _ = trellis.shape
    k, n = k16 * 16, n16 * 16
    dev = trellis.device
    st = decode_states_exl3(trellis)
    W = lut.to(dev)[st][:, lab._tile_perm(dev)].view(k16, n16, 16, 16).permute(0, 2, 1, 3).reshape(k, n)
    H = lab._h128(dev)
    A = torch.matmul(H, W.view(k // 128, 128, n)).view(k, n)
    A = torch.matmul(A.view(k, n // 128, 128), H).view(k, n)
    return A * suh.to(dev, torch.float32)[:, None] * svh.to(dev, torch.float32)[None]


def bytes_ledger(k: int, n: int, K: int, codebook: str) -> dict:
    trellis = k * n * K // 8
    scales = 2 * (k + n)                      # suh + svh fp16
    table = 64 if codebook.startswith("cptc") else 0   # one 64-byte E2M5 table per rate, shared model-wide (amortized ~0)
    return {"trellis": trellis, "scales_fp16": scales, "table_shared_per_rate": table, "per_matrix_total": trellis + scales,
            "bpw_incl_scales": (trellis + scales) * 8 / (k * n)}
