"""Overnight Job 3 Stage C: Full 7-width BF16 measurement (2/2, 2/3, 3/2, 3/3, 3/4, 4/3, 4/4)
across the 96 experts in L24, L28, L32, L48, L52, L56 with pristine H.clone() & invariance checks.

Outputs:
  - runs/gemini-bf16-midlate/metrics/l{ll}e{eee}.json (same schema as runs/pilot-metrics)
  - runs/gemini-bf16-midlate/summary.csv & summary.json (layer-level curves + flip counts + marginal gain/bit)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.functional import relu, rms_norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pilot_codec import DEV, encode
from pilot_measure import background, base_expert, examples, gather, metrics

OUT = ROOT / "runs/gemini-bf16-midlate"
MET = OUT / "metrics"
CAP_ROOT = Path(os.environ.get("ERGO_MIDLATE_CAP", "./scratch/ergo-midlate-cap"))
TMP = Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-midlate-temp"))
DEV_TOOL = ROOT / "runs/depth-a/tool.npy"
LAYERS = [24, 28, 32, 48, 52, 56]
WIDTH_GRID = {2: [2, 3], 3: [2, 3, 4], 4: [3, 4]}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_summary(plan: dict) -> None:
    rows = []
    agg = {}
    widths = ["u2d2", "u2d3", "u3d2", "u3d3", "u3d4", "u4d3", "u4d4"]
    for l in LAYERS:
        info = plan["layers"][str(l)]
        lw = info["layer_weight"]
        recs = [json.loads((MET / f"l{l:02d}e{e:03d}.json").read_text(encoding="utf-8")) for e in info["experts"]]
        vals = {w: np.array([r["scores"][w]["relative_rms"] for r in recs]) for w in widths}
        ship = np.array([r["scores"]["shipped"]["relative_rms"] for r in recs])
        w_32_beats_23 = int((vals["u3d2"] < vals["u2d3"]).sum())
        w_43_beats_34 = int((vals["u4d3"] < vals["u3d4"]).sum())
        med = {w: float(np.median(vals[w])) for w in widths}
        # Marginal KL-weighted squared-RMS reduction per 4 MiB bit (x1e-3), matching README table
        best5 = min(med["u2d3"], med["u3d2"])
        best7 = min(med["u4d3"], med["u3d4"])
        mg = {
            "22_to_best5": 1000.0 * lw * (med["u2d2"] ** 2 - best5 ** 2),
            "best5_to_33": 1000.0 * lw * (best5 ** 2 - med["u3d3"] ** 2),
            "33_to_best7": 1000.0 * lw * (med["u3d3"] ** 2 - best7 ** 2),
            "best7_to_44": 1000.0 * lw * (best7 ** 2 - med["u4d4"] ** 2),
            "33_to_44_per_bit": 1000.0 * lw * (med["u3d3"] ** 2 - med["u4d4"] ** 2) / 2.0,
        }
        row = {
            "layer": l,
            "native": f"{info['native'][0]}/{info['native'][1]}",
            "lw": round(lw, 4),
            "n_experts": len(recs),
            "shipped_med": round(float(np.median(ship)), 5),
            **{f"{w}_med": round(med[w], 5) for w in widths},
            "u3d2_beats_u2d3": f"{w_32_beats_23}/{len(recs)}",
            "u4d3_beats_u3d4": f"{w_43_beats_34}/{len(recs)}",
            **{f"mg_{k}": round(v, 3) for k, v in mg.items()},
        }
        rows.append(row)
        agg[str(l)] = row

    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    print("Wrote runs/gemini-bf16-midlate/summary.csv and summary.json", flush=True)


@torch.inference_mode()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    MET.mkdir(parents=True, exist_ok=True)

    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    n_fit = json.loads((CAP_ROOT / "fit/design.json").read_text(encoding="utf-8"))["tokens"]
    n_dev = json.loads((CAP_ROOT / "dev/design.json").read_text(encoding="utf-8"))["N"]
    tools = torch.from_numpy(np.load(DEV_TOOL))
    ck_dir = OUT / "bf16-sha"

    def act(x, u):
        return relu(x @ u).square_()

    t_all = time.monotonic()
    for l in LAYERS:
        info = plan["layers"][str(l)]
        experts = info["experts"]
        train = examples(CAP_ROOT / "fit", l, n_fit)
        test = examples(CAP_ROOT / "dev", l, n_dev)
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
                quartile=info["meta"][str(e)]["quartile"],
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

            if (i + 1) % 4 == 0 or (i + 1) == len(experts):
                print(
                    f"  L{l:02d} {i+1}/{len(experts)} ({name}, {rec['seconds']:.1f}s) "
                    f"2/2={scores['u2d2']['relative_rms']:.4f} 2/3={scores['u2d3']['relative_rms']:.4f} "
                    f"3/2={scores['u3d2']['relative_rms']:.4f} 3/3={scores['u3d3']['relative_rms']:.4f} "
                    f"4/3={scores['u4d3']['relative_rms']:.4f} 4/4={scores['u4d4']['relative_rms']:.4f}",
                    flush=True,
                )
        del train, test, xp, hs
        torch.cuda.empty_cache()

    write_summary(plan)
    print(f"All 96 mid/late BF16 experts completed in {(time.monotonic()-t_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
