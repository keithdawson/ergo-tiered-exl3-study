"""Experiment 3 v2 Stage C: Full 64-layer 6-profile forward on clean v2 matrices (runs/gemini-l10-l40-v2/forward/)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import gemini_l10_forward as fwd

# Redirect cleanly to new versioned v2 directories & state files (leaves v1 100% untouched!)
fwd.BASE = ROOT / "runs/gemini-l10-l40-v2"
fwd.MAT = fwd.BASE / "matrices"
fwd.OUT = fwd.BASE / "forward"

_orig_main = fwd.main


def main() -> None:
    # Verify neither state file exists before starting.
    for ext in ("a", "b"):
        p = Path(os.environ.get("ERGO_STATE_DIR", "./scratch/route-state")) / f"gemini-l10-l40.{ext}"
        assert not p.exists(), f"Stale state file {p}"
    _orig_main()


if __name__ == "__main__":
    main()
