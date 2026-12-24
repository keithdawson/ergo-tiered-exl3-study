"""GPU (torch) reconstruction of EXL3 mul1 trellis tensors, as used by the HawkBearPig Ergo packs.

A tensor is stored as the quadruple {trellis, suh, svh, mul1}:
    trellis  int16 [in/16, out/16, 16*bits]  bitstream of 256 16x16-tile values per tile
    suh      fp16  [in]                       input sign/scale vector
    svh      fp16  [out]                      output sign/scale vector
The effective weight in (in, out) orientation is  diag(suh) . H . W~ . H . diag(svh),
with H = blockdiag(H128 / sqrt(128)) and W~ the decoded tiles. Value i of a tile is read
from a 16-bit window of the tile's bitstream ending at bit (i+1)*bits, wrapping around,
and mapped through the mul1 codebook:
    x = idx * 0x83DCD12D (mod 2^32);  v = fp16((1024 + bytesum(x)) * K_INV + K_BIAS)
This matches the numpy reference in tools/ergo_stream/test_exl3_mul1.py, which was
verified against Amazon's BF16 weights (cos 0.9993-0.9998).
"""

from __future__ import annotations

import numpy as np
import torch

_CACHE: dict = {}


def _mul1_lut(dev) -> torch.Tensor:
    key = ("lut", str(dev))
    if key not in _CACHE:
        idx = np.arange(65536, dtype=np.uint64)
        x = (idx * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
        s = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
        k_inv = np.float64(np.array([0x1EEE], np.uint16).view(np.float16)[0])
        k_bias = np.float64(np.array([0xC931], np.uint16).view(np.float16)[0])
        v = ((1024.0 + s.astype(np.float64)) * k_inv + k_bias).astype(
            np.float16
        )  # one RNE rounding
        _CACHE[key] = torch.from_numpy(v.astype(np.float32)).to(dev)
    return _CACHE[key]


def _tile_perm(dev) -> torch.Tensor:
    """perm[p] = index t of the decoded value that lands at tile position p = k*16 + n."""
    key = ("perm", str(dev))
    if key not in _CACHE:
        perm = np.empty(256, np.int64)
        for lane in range(32):
            for j in range(8):
                k = 2 * (lane & 3) + (0, 1, 8, 9)[j & 3]
                n = 2 * ((lane >> 3) + (4 if j >= 4 else 0)) + ((lane >> 2) & 1)
                perm[k * 16 + n] = lane * 8 + j
        _CACHE[key] = torch.from_numpy(perm).to(dev)
    return _CACHE[key]


def _window(bits: int, dev):
    key = ("win", bits, str(dev))
    if key not in _CACHE:
        nbits, nwords = 256 * bits, 8 * bits
        t = np.arange(256)
        b0 = (t * bits + bits - 16 + nbits) % nbits
        j = b0 >> 5
        _CACHE[key] = (
            torch.from_numpy(j).to(dev),
            torch.from_numpy((j + 1) % nwords).to(dev),
            torch.from_numpy(48 - (b0 & 31)).to(dev),
        )
    return _CACHE[key]


def _h128(dev) -> torch.Tensor:
    key = ("h", str(dev))
    if key not in _CACHE:
        h = np.ones((1, 1))
        while h.shape[0] < 128:
            h = np.block([[h, h], [h, -h]])
        _CACHE[key] = torch.from_numpy((h / np.sqrt(128.0)).astype(np.float32)).to(dev)
    return _CACHE[key]


def decode_tiles(trellis: torch.Tensor) -> torch.Tensor:
    """trellis int16 [k16, n16, 16*bits] (on GPU) -> W~ fp32 [k16*16, n16*16]."""
    k16, n16, words = trellis.shape
    bits = words // 16
    dev = trellis.device
    u16 = trellis.reshape(-1, words).to(torch.int64) & 0xFFFF
    u32 = (u16[:, 1::2] << 16) | u16[:, 0::2]  # [tiles, 8*bits]
    del u16
    j0, j1, sh = _window(bits, dev)
    combo = (u32[:, j0] << 32) | u32[:, j1]  # [tiles, 256]
    del u32
    idx = torch.bitwise_right_shift(combo, sh) & 0xFFFF
    del combo
    vals = _mul1_lut(dev)[idx]  # [tiles, 256] fp32
    del idx
    tiles = vals[:, _tile_perm(dev)]  # tile-major k*16+n
    del vals
    return tiles.view(k16, n16, 16, 16).permute(0, 2, 1, 3).reshape(k16 * 16, n16 * 16)


def reconstruct(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    dtype=torch.bfloat16,
    col_chunk: int | None = None,
) -> torch.Tensor:
    """Effective weight in (in, out) orientation, cast to `dtype`.

    col_chunk (multiple of 128) bounds the fp32 working set for very wide matrices (the head)."""
    k16, n16, _ = trellis.shape
    k, n = k16 * 16, n16 * 16
    dev = trellis.device
    H = _h128(dev)
    su = suh.to(dev, torch.float32)
    sv = svh.to(dev, torch.float32)
    step = n if col_chunk is None else col_chunk
    assert step % 128 == 0
    out = torch.empty(k, n, dtype=dtype, device=dev)
    for c0 in range(0, n, step):
        c1 = min(n, c0 + step)
        W = decode_tiles(trellis[:, c0 // 16 : c1 // 16])
        w = c1 - c0
        A = torch.matmul(H, W.view(k // 128, 128, w)).view(k, w)
        del W
        A = torch.matmul(A.view(k, w // 128, 128), H).view(k, w)
        A.mul_(su[:, None]).mul_(sv[None, c0:c1])
        out[:, c0:c1] = A.to(dtype)
        del A
    return out


def bits_of(trellis: torch.Tensor) -> int:
    return trellis.shape[2] // 16
