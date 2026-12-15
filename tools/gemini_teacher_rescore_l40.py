"""Stage 1A: True BF16-Teacher Rescore of Whole-Layer L40 Bit-Swap (all 8 profiles, split at L40,
reusing runs/gemini-l40-bitswap/matrices/ — ZERO downloads, ZERO encoding!).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import gemini_l40_bitswap_forward as l40
from gemini_bf16_scorer import score_against_bf16_teacher

l40.OUT = ROOT / "runs/gemini-bf16-rescore/l40-bitswap"

CONTRASTS = [
    ("tb64_minus_u33", 4, 3),
    ("tb96_minus_u33", 5, 3),
    ("two128_minus_u33", 6, 3),
    ("asym43_minus_u33", 7, 3),
    ("tb64_minus_fresh44", 4, 2),
    ("u33_minus_fresh44", 3, 2),
    ("two128_minus_tb64", 6, 4),
    ("asym43_minus_tb64", 7, 4),
    ("fresh44_minus_ship", 2, 0),
]


def _score_bf16(path: Path, out: Path, panel, N: int, profiles: list[str]) -> None:
    score_against_bf16_teacher(path, out, panel, N, profiles, CONTRASTS)


l40.score_dual_ref = _score_bf16

if __name__ == "__main__":
    l40.main()
