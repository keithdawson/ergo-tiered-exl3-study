"""Stage 2C: Full 7-width BF16 measurement (2/2, 2/3, 3/2, 3/3, 3/4, 4/3, 4/4) across Claude's
prioritized GPU-margin spot-check experts with pristine H.clone() & invariance checks.

Outputs:
  - runs/gemini-spotchecks/metrics/l{ll}e{eee}.json (standard pilot-metrics schema)
  - runs/gemini-spotchecks/summary.csv & summary.json (per-layer median curves + flip counts)
  - runs/gemini-spotchecks/predicted_vs_measured.csv (direct validation of Claude's error_model.json!)
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import time
import os
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.functional import relu, rms_norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pilot_codec import DEV, encode
from pilot_measure import background, base_expert, examples, gather, metrics

OUT = ROOT / "runs/gemini-spotchecks"
MET = OUT / "metrics"
TMP = Path(os.environ.get("ERGO_SPOTCHECKS_TEMP_DIR", "cache/ergo-spotchecks-temp"))
DEV_TOOL = ROOT / "runs/depth-a/tool.npy"
ERROR_MODEL = ROOT / "runs/claude-residence-dp/error_model.json"
WIDTH_GRID = {2: [2, 3], 3: [2, 3, 4], 4: [3, 4]}
TAG_TO_PAIR = {
    "u2d2": "2/2",
    "u2d3": "2/3",
    "u3d2": "3/2",
    "u3d3": "3/3",
    "u3d4": "3/4",
    "u4d3": "4/3",
    "u4d4": "4/4",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_summaries(plan: dict) -> None:
    em = json.loads(ERROR_MODEL.read_text(encoding="utf-8"))
    em_by_l = {int(row["layer"]): row for row in em["layers"]}
    widths = list(TAG_TO_PAIR.keys())

    layer_rows = []
    agg = {}
    pvm_rows = []

    for ls in sorted(plan["layers"], key=int):
        l = int(ls)
        info = plan["layers"][ls]
        lw = info["layer_weight"]
        pred_map = em_by_l[l]["rel_rms"]
        recs = [json.loads((MET / f"l{l:02d}e{e:03d}.json").read_text(encoding="utf-8")) for e in info["experts"]]
        vals = {w: np.array([r["scores"][w]["relative_rms"] for r in recs]) for w in widths}
        ship = np.array([r["scores"]["shipped"]["relative_rms"] for r in recs])
        w_32 = int((vals["u3d2"] < vals["u2d3"]).sum())
        w_43 = int((vals["u4d3"] < vals["u3d4"]).sum())
        med = {w: float(np.median(vals[w])) for w in widths}

        row = {
            "layer": l,
            "native": f"{info['native'][0]}/{info['native'][1]}",
            "lw": round(lw, 4),
            "n_experts": len(recs),
            "source_in_em": em_by_l[l]["source"],
            "shipped_med": round(float(np.median(ship)), 5),
            **{f"{w}_med": round(med[w], 5) for w in widths},
            **{f"{w}_pred": round(float(pred_map[TAG_TO_PAIR[w]]), 5) for w in widths},
            "u2d2_rel_err_pct": round(100.0 * (pred_map["2/2"] - med["u2d2"]) / max(med["u2d2"], 1e-12), 2),
            "u3d3_rel_err_pct": round(100.0 * (pred_map["3/3"] - med["u3d3"]) / max(med["u3d3"], 1e-12), 2),
            "u4d3_rel_err_pct": round(100.0 * (pred_map["4/3"] - med["u4d3"]) / max(med["u4d3"], 1e-12), 2),
            "u3d2_beats_u2d3": f"{w_32}/{len(recs)}",
            "u4d3_beats_u3d4": f"{w_43}/{len(recs)}",
        }
        layer_rows.append(row)
        agg[ls] = row

        for r in recs:
            e = r["expert"]
            m = info["meta"][str(e)]
            pvm_rows.append(
                {
                    "layer": l,
                    "expert": e,
                    "priority": round(m["priority"], 2),
                    "top_cap": m["top_cap"],
                    "chosen_dp": m["chosen_dp"],
                    "native": m["native_dp"],
                    "fit_tok": r["fit"],
                    "dev_tok": r["dev"],
                    "tool_tok": r["tool"],
                    **{f"meas_{w}": round(r["scores"][w]["relative_rms"], 6) for w in widths},
                    **{f"pred_{w}": round(float(pred_map[TAG_TO_PAIR[w]]), 6) for w in widths},
                    "ratio_22_meas_over_pred": round(r["scores"]["u2d2"]["relative_rms"] / max(pred_map["2/2"], 1e-12), 4),
                    "ratio_33_meas_over_pred": round(r["scores"]["u3d3"]["relative_rms"] / max(pred_map["3/3"], 1e-12), 4),
                    "u4d3_beats_u3d4": int(r["scores"]["u4d3"]["relative_rms"] < r["scores"]["u3d4"]["relative_rms"]),
                }
            )

    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
        w.writeheader()
        w.writerows(layer_rows)
    (OUT / "summary.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")

    with (OUT / "predicted_vs_measured.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pvm_rows[0].keys()))
        w.writeheader()
        w.writerows(pvm_rows)

    print("Wrote runs/gemini-spotchecks/{summary.csv,summary.json,predicted_vs_measured.csv}", flush=True)


@torch.inference_mode()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    MET.mkdir(parents=True, exist_ok=True)

    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    tools = torch.from_numpy(np.load(DEV_TOOL))
    ck_dir = OUT / "bf16-sha"

    def act(x, u):
        return relu(x @ u).square_()

    t_all = time.monotonic()
    for ls in sorted(plan["layers"], key=int):
        l = int(ls)
        info = plan["layers"][ls]
        experts = info["experts"]
        fit_dir = Path(info["fit_dir"])
        dev_dir = Path(info["dev_dir"])
        n_fit = json.loads((fit_dir / "design.json").read_text(encoding="utf-8"))["tokens"]
        n_dev = json.loads((dev_dir / "design.json").read_text(encoding="utf-8"))["N"]

        train = examples(fit_dir, l, n_fit)
        test = examples(dev_dir, l, n_dev)
        xp, hs = background(train[0])

        for i, e in enumerate(experts):
            name = f"l{l:02d}e{e:03d}"
            marker = MET / f"{name}.json"
            if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("complete"):
                continue

            t0 = time.monotonic()
            src = TMP / f"{name}.safetensors"
            assert sha256(src) == (ck_dir / f"{name}.sha256").read_text(encoding="utf-8").strip()

            raw = load_file(str(src), device="cuda:0")
            u0, d0, scale = base_expert(l, e)
            xc, wc, _ = gather(train, e)
            x, w, ix = gather(test, e)
            s = float(wc.sum())
            assert s > 0 and len(x) > 0
            strict = tools[ix].to(DEV)

            def pred(u, d):
                return (rms_norm((act(x, u) @ d).float(), (8192,), eps=1e-12) * scale).bfloat16()

            ref = pred(raw["up_proj"], raw["down_proj"])
            scores = {"shipped": metrics(pred(u0, d0), ref, w, strict)}
            codec = {}

            Hu = hs.mul(0.01 * s / len(train[0]))
            for xx, ww in zip(xc.split(4096), wc.split(4096)):
                a = xx.float()
                Hu.addmm_((a * ww[:, None]).T, a, alpha=1.0 / len(train[0]))
            Hu_snap = Hu.clone() if i == 0 else None

            verify = (i == 0)
            for ku, d_list in WIDTH_GRID.items():
                u_val, codec[f"up{ku}"] = encode(raw["up_proj"], Hu.clone(), 1, ku, "up", l, verify=verify)
                if Hu_snap is not None:
                    assert torch.equal(Hu, Hu_snap), f"Hu mutated on up{ku}!"

                Hd = torch.zeros((4096, 4096), device=DEV)
                for xx, ww in zip(xc.split(4096), wc.split(4096)):
                    a = act(xx, u_val).float()
                    Hd.addmm_((a * ww[:, None]).T, a)
                for part in xp.split(4096):
                    a = act(part, u_val).float()
                    Hd.addmm_(a.T, a, alpha=0.01 * s / len(xp))
                Hd_snap = Hd.clone() if i == 0 else None

                for kd in d_list:
                    tag = f"u{ku}d{kd}"
                    d_val, codec[tag] = encode(raw["down_proj"], Hd.clone(), 1.01 * s, kd, "down", l, verify=verify)
                    if Hd_snap is not None:
                        assert torch.equal(Hd, Hd_snap), f"Hd mutated on {tag}!"
                    scores[tag] = metrics(pred(u_val, d_val), ref, w, strict)
                    del d_val
                del Hd, Hd_snap, u_val

            del Hu, Hu_snap, raw, u0, d0, scale
            rec = dict(
                layer=l,
                expert=e,
                native=info["native"],
                spotcheck_meta=info["meta"][str(e)],
                fit=len(xc),
                dev=len(x),
                tool=int(strict.sum()),
                scores=scores,
                codec=codec,
                seconds=round(time.monotonic() - t0, 2),
                complete=True,
            )
            tmp_j = marker.with_suffix(".partial")
            tmp_j.write_bytes(json.dumps(rec, indent=2).encode("utf-8"))
            tmp_j.replace(marker)
            torch.cuda.empty_cache()

            print(
                f"  L{l:02d} {i+1}/{len(experts)} ({name}, {rec['seconds']:.1f}s) "
                f"2/2={scores['u2d2']['relative_rms']:.4f} 3/3={scores['u3d3']['relative_rms']:.4f} "
                f"3/4={scores['u3d4']['relative_rms']:.4f} 4/3={scores['u4d3']['relative_rms']:.4f} "
                f"4/4={scores['u4d4']['relative_rms']:.4f}",
                flush=True,
            )
        del train, test, xp, hs
        torch.cuda.empty_cache()

    write_summaries(plan)
    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)
        print(f"Cleaned temporary BF16 folder: {TMP}", flush=True)
    print(f"All {plan['total_experts']} spot-check experts completed in {(time.monotonic()-t_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
