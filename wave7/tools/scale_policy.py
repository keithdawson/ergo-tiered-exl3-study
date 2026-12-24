"""Source-aware validation of EXL3 scale vectors (suh/svh) — replaces the Wave 7A "no zero entry" rule.

Evidence (runs/wave7a-repair/evidence/scale_evidence.json; real L1/5/32/63 of v3-385, Arm2, Hawk 3.25):
  * every zero is an input-side `suh` entry of a down projection (expert down, shared down; 2 entries on one L5 expert
    up); the smallest non-zero magnitude equals the smallest FP16 subnormal (5.96e-8), i.e. FP16 underflow of scales
    for near-zero source rows; decoded rows are exactly zero there and nowhere else;
  * the zero masks reproduce across independent pipelines (Hawk 3.25 vs v3-385 Jaccard .92-.99; v3-385 vs Arm2 .92-.998);
  * no wholly-zero vector exists. The exllamav3 quantizer can also force `svh` to zero for an all-zero output channel.

Calibration (w7-postA-20261222-01), from the independently verified 64-layer Wave 7 Arm A build evidence
(runs/coordinator-w7-review/arm_a_verification.json): 14,193 zeroed vectors (1,565,856 zeros), 0 unexpected sites,
0 non-finite, 0 wholly zero. They include FP16 subnormal underflow (6,899 vectors whose smallest non-zero magnitude is
2^-24) and intrinsic dead/near-zero BF16 source rows (3,580 "gap" vectors with smallest non-zero > 1e-4, corroborated
against v3-385/arm2 at 97.45% Jaccard with only_ref=0). The other 3,714 vectors fall between those two buckets and were
not separately corroborated. Source energy fraction of the zeroed channels: max 2.83e-5 (L5 down_proj.206), 53 vectors
above 1e-6, none above 1e-4. MAX_ZERO_ENERGY = 1e-4 is below one average row of 4096 (2.44e-4).
The former upper bound on rms_rel_max (1e-3 of the tensor's MEDIAN row RMS) was removed: when most rows are near zero
the median sits in the zero tail and the ratio explodes (9,450 of 9,503 Arm A failures were RMS-only). rms_rel_max is
still required to be finite and non-negative (fail closed) and is reported for observability only.

Hard FAIL (never waived): wrong dtype/shape, non-finite, wholly zero vector, |s| > MAX_ABS, a zero whose build-time
source evidence shows material energy (> MAX_ZERO_ENERGY of the tensor) or is missing/non-finite/negative in either
field, zero indices that disagree with the recorded
build-time evidence (record says index i is non-zero / evidence missing for a tensor with zeros in a Wave 7 build).
REVIEW (blocks promotion until a person signs off; reported with counts, energy and tensors): zeros on a side/kind never
observed in the reference evidence, or (legacy, no build-time evidence) zeros not corroborated by the independent
reference masks. PASS: zeros explained by build-time source evidence (tiny rows/columns) or corroborated by reference masks.
"""
from __future__ import annotations

import math

import numpy as np

MAX_ABS = 1.0e4             # observed real maxima are far below (see evidence); FP16 max is 65504
MAX_ZERO_ENERGY = 1.0e-4    # source energy fraction a zeroed channel set may carry (Arm A 64-layer max 2.83e-5)
EXPECTED_ZERO_SITES = {("expert_down", "suh"), ("shared_down", "suh"), ("dense_down", "suh"), ("expert_up", "suh")}


def site(base: str, side: str) -> tuple[str, str]:
    if ".down_proj." in base:
        k = "expert_down"
    elif ".up_proj." in base:
        k = "expert_up"
    elif base.endswith("shared_down_proj"):
        k = "shared_down"
    elif base.endswith("shared_up_proj"):
        k = "shared_up"
    elif base.endswith("feed_forward.down"):
        k = "dense_down"
    elif base.endswith("feed_forward.up"):
        k = "dense_up"
    else:
        k = base.rsplit(".", 1)[-1]
    return k, side


def check_vector(base: str, side: str, v: np.ndarray, expect_len: int, evidence: dict | None, ref_masks: list[set] | None,
                 build_evidence_required: bool) -> dict:
    """Returns {"status": PASS|REVIEW|FAIL, "reasons": [...], "zeros": n, ...} for one scale vector."""
    out = {"tensor": base, "side": side, "status": "PASS", "reasons": [], "zeros": 0}
    if v.dtype != np.float16 or v.shape != (expect_len,):
        return dict(out, status="FAIL", reasons=[f"dtype/shape {v.dtype}{v.shape} != float16({expect_len},)"])
    f = v.astype(np.float32)
    if not np.isfinite(f).all():
        return dict(out, status="FAIL", reasons=["non-finite entries"], nonfinite=int((~np.isfinite(f)).sum()))
    z = f == 0
    out["zeros"] = int(z.sum())
    if z.all():
        return dict(out, status="FAIL", reasons=["wholly zero vector"])
    if np.abs(f).max() > MAX_ABS:
        return dict(out, status="FAIL", reasons=[f"|s| max {float(np.abs(f).max()):.3g} > {MAX_ABS:g}"])
    if not z.any():
        if evidence is not None and evidence.get(f"{side}_zero", 0):
            return dict(out, status="FAIL", reasons=["build evidence records zeros that are not in the stored vector"])
        return out
    idx = set(np.flatnonzero(z).tolist())
    s = site(base, side)
    if evidence is not None:
        rec = set(evidence.get(f"{side}_zero_idx", []))
        if rec != idx:
            return dict(out, status="FAIL", reasons=[f"zero indices differ from build-time evidence ({len(idx ^ rec)} differ)"])
        try:
            e = float(evidence.get(f"{side}_zero_src_energy_frac", 1.0))
            r = float(evidence.get(f"{side}_zero_src_rms_rel_max", 1.0))
        except (TypeError, ValueError):
            return dict(out, status="FAIL", reasons=["unparseable source energy evidence"])
        out.update(energy_frac=e, rms_rel_max=r)
        # C4 (w7r-20261221-02): explicit finiteness + range checks; a bare `>` comparison is False for NaN (fail-open).
        if not (math.isfinite(e) and math.isfinite(r) and 0.0 <= e <= MAX_ZERO_ENERGY and r >= 0.0):
            return dict(out, status="FAIL", reasons=[f"invalid or excessive source energy {e} (rms rel {r})"])
        if s not in EXPECTED_ZERO_SITES:
            out.update(status="REVIEW", reasons=[f"zeros at an unobserved site {s} (explained by tiny source channels)"])
        return out
    if build_evidence_required:
        return dict(out, status="FAIL", reasons=["zeros present but no build-time source evidence recorded"])
    # legacy checkpoints: corroborate with independent reference masks
    if ref_masks:
        union = set().union(*ref_masks)
        novel = idx - union
        out["corroborated"] = len(idx) - len(novel)
        if novel or s not in EXPECTED_ZERO_SITES:
            out.update(status="REVIEW", reasons=[f"{len(novel)} zero(s) not in reference masks; site {s}"], novel=len(novel))
        return out
    out.update(status="REVIEW", reasons=["zeros without build evidence or reference masks"])
    return out


def summarize(results: list[dict]) -> dict:
    st = {"PASS": 0, "REVIEW": 0, "FAIL": 0}
    for r in results:
        st[r["status"]] += 1
    return {"vectors": len(results), **st, "zeros": sum(r["zeros"] for r in results),
            "fail": [r for r in results if r["status"] == "FAIL"][:10], "review": [r for r in results if r["status"] == "REVIEW"][:10],
            "status": "FAIL" if st["FAIL"] else ("REVIEW" if st["REVIEW"] else "PASS")}
