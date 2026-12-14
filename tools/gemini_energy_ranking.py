"""Experiment 2: Zero-leak comparison of normalized gate^2 vs gate^2 * output_energy (P_e) on the 192-expert pilot.

Strictly computes BOTH ranking signals on fit activations ($ERGO_PILOT_CAPTURE) using shipped
EXL3 expert outputs, with identical domain weights, and scores strictly on independent dev measurements
(runs/pilot-metrics/l*.json) using incremental gated/tool error vs BOTH fresh native-width and shipped.

Outputs exclusively to runs/gemini-energy/. Does not modify existing runs/ or model files.
"""
from __future__ import annotations

import csv
import json
import os
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.functional import relu, rms_norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pilot_codec import DEV, reconstruct

PACK = next((ROOT / "models").glob("Ergo*"))
FIT_DIR = Path(os.environ.get("ERGO_PILOT_CAPTURE", "./scratch/ergo-pilot-capture"))
PILOT_DIR = ROOT / "runs/pilot-metrics"
OUT = ROOT / "runs/gemini-energy"
OUT.mkdir(parents=True, exist_ok=True)


def build_fit_token_domain_weights(design: dict) -> tuple[np.ndarray, list[str]]:
    """Map every token in $ERGO_PILOT_CAPTURE to its exact row domain and equal-domain weight."""
    row_meta = {}
    for line in (ROOT / "runs/ergo-v2-5500k/rows.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        row_meta[r["id"]] = (r["domain"], int(r["length"]))

    # Match kl_depth_probe.layout(): rows are packed sequentially in design['ids'] order with exact length.
    tok_dom = []
    dom_counts: dict[str, int] = {}
    for rid in design["ids"]:
        dom, ln = row_meta[rid]
        tok_dom.extend([dom] * ln)
        dom_counts[dom] = dom_counts.get(dom, 0) + ln
    assert len(tok_dom) == int(design["tokens"]), (len(tok_dom), design["tokens"])

    n_doms = len(dom_counts)
    dom_w = np.array([1.0 / (n_doms * dom_counts[d]) for d in tok_dom], dtype=np.float64)
    return dom_w, sorted(dom_counts)


@torch.inference_mode()
def load_shipped_expert(sf, layer: int, expert: int):
    pre = f"layers.{layer}.feed_forward."

    def mat(key: str):
        name = f"{pre}{key}.{expert}."
        return reconstruct(*(sf.get_tensor(name + s) for s in ("trellis", "suh", "svh")))

    u = mat("up_proj")
    d = mat("down_proj")
    scale = sf.get_tensor(pre + "expert_output_norm.scale")[expert].clone()
    return u, d, scale


@torch.inference_mode()
def main() -> None:
    t0 = time.monotonic()
    design = json.loads((FIT_DIR / "design.json").read_text(encoding="utf-8"))
    n_tok = int(design["tokens"])
    dom_w_np, domains = build_fit_token_domain_weights(design)
    dom_w = torch.from_numpy(dom_w_np).to(DEV)
    print(f"Fit capture verified: {n_tok} tokens across {len(domains)} keep domains.")

    # Load all 192 pilot dev metric records grouped by layer
    by_layer: dict[int, list[dict]] = {}
    for p in sorted(PILOT_DIR.glob("l*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        by_layer.setdefault(int(rec["layer"]), []).append(rec)

    expert_rows: list[dict] = []
    for layer in sorted(by_layer):
        recs = sorted(by_layer[layer], key=lambda r: int(r["expert"]))
        files = sorted(FIT_DIR.glob(f"input-{layer:02d}-*.safetensors"))
        assert files, f"Missing fit capture for L{layer}"
        samples = [load_file(str(f)) for f in files]
        x_all = torch.cat([s["x"] for s in samples])
        idx_all = torch.cat([s["idx"] for s in samples])
        w_all = torch.cat([s["w"] for s in samples])
        assert x_all.shape == (n_tok, 8192)

        with safe_open(str(PACK / f"layer-{layer:03d}.safetensors"), framework="pt", device="cuda:0") as sf:
            for rec in recs:
                e = int(rec["expert"])
                uk, dk = rec["native"]
                nat_key = f"u{uk}d{dk}"
                pos, slot = torch.where(idx_all == e)
                assert len(pos) == int(rec["fit"]), (layer, e, len(pos), rec["fit"])

                # Compute fit gate^2 and fit gate^2 * output_energy (P_e) with ZERO double-weighting
                u0, d0, scale = load_shipped_expert(sf, layer, e)
                g2_sum = 0.0
                pe_sum = 0.0
                g2_dom = 0.0
                pe_dom = 0.0
                y2_sum = 0.0

                for p_blk, s_blk in zip(pos.split(4096), slot.split(4096)):
                    xb = x_all[p_blk].to(DEV)
                    gb = w_all[p_blk, s_blk].double().to(DEV)
                    dw = dom_w[p_blk]
                    g2 = gb * gb
                    act = relu(xb @ u0).square_()
                    y = (rms_norm((act @ d0).float(), (8192,), eps=1e-12) * scale).float()
                    # mean-square output per token (identical unit to pilot_measure.py denom)
                    y2 = y.square().mean(-1).double()

                    g2_sum += float(g2.sum())
                    pe_sum += float((g2 * y2).sum())
                    g2_dom += float((dw * g2).sum())
                    pe_dom += float((dw * g2 * y2).sum())
                    y2_sum += float(y2.sum())

                sc = rec["scores"]
                s_ship = sc["shipped"]
                s_nat = sc[nat_key]
                s_22 = sc["u2d2"]

                expert_rows.append(
                    dict(
                        layer=layer,
                        expert=e,
                        native=f"{uk}/{dk}",
                        tag=rec["tag"],
                        fit_tokens=len(pos),
                        dev_tokens=int(rec["dev"]),
                        tool_tokens=int(rec["tool"]),
                        fit_g2_raw=g2_sum,
                        fit_pe_raw=pe_sum,
                        fit_g2_dom=g2_dom,
                        fit_pe_dom=pe_dom,
                        fit_mean_y2=y2_sum / max(1, len(pos)),
                        # Independent DEV metrics
                        dev_gated_ref=float(s_ship["gated_ref"]),
                        dev_tool_ref=float(s_ship["tool_ref"]),
                        dev_inc_sse_vs_nat=float(s_22["gated_sse"] - s_nat["gated_sse"]),
                        dev_inc_tool_vs_nat=float(s_22["tool_sse"] - s_nat["tool_sse"]),
                        dev_inc_sse_vs_ship=float(s_22["gated_sse"] - s_ship["gated_sse"]),
                        dev_inc_tool_vs_ship=float(s_22["tool_sse"] - s_ship["tool_sse"]),
                        dev_22_rms=float(s_22["relative_rms"]),
                        dev_nat_rms=float(s_nat["relative_rms"]),
                    )
                )
        del x_all, idx_all, w_all
        torch.cuda.empty_cache()
        print(f"  L{layer:02d} done ({time.monotonic() - t0:.1f}s)")

    # Write per-expert CSV
    with (OUT / "experts.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(expert_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(expert_rows)

    # Evaluate within-layer matched-byte demotion (lowest k of 16 experts -> 2/2)
    # Compare:
    #   1) fit_g2_dom  (equal-domain weighted gate^2 share)
    #   2) fit_pe_dom  (equal-domain weighted gate^2 * output_energy)
    #   3) fit_g2_raw  (token-weighted fit gate^2)
    #   4) fit_pe_raw  (token-weighted fit gate^2 * output_energy)
    #   5) oracle_dev_ref (ORACLE DIAGNOSTIC ONLY: dev gated_ref)
    #   6) oracle_dev_inc (ORACLE LOWER BOUND: true dev incremental SSE vs fresh native)
    rules = [
        ("fit_g2_dom", "fit_g2_dom"),
        ("fit_pe_dom", "fit_pe_dom"),
        ("fit_g2_raw", "fit_g2_raw"),
        ("fit_pe_raw", "fit_pe_raw"),
        ("ORACLE_dev_ref", "dev_gated_ref"),
        ("ORACLE_dev_inc", "dev_inc_sse_vs_nat"),
    ]

    by_l: dict[int, list[dict]] = {}
    for r in expert_rows:
        by_l.setdefault(r["layer"], []).append(r)

    # Compute correlation between fit_mean_y2 and dev energy / error, and rank agreement
    summary = {"elapsed_s": round(time.monotonic() - t0, 1), "by_k": {}, "layer_breakdown_k6": {}}
    print("\n=== Within-Layer Matched-Byte Demotion (k of 16 experts -> 2/2 across all 12 layers) ===")
    for k in (4, 6, 8):
        print(f"\n--- k = {k}/16 demoted per layer ({k*12}/192 experts total) ---")
        k_res = {}
        sets_by_rule: dict[str, set[tuple[int, int]]] = {}
        for rname, key in rules:
            tot_sse_nat = tot_tool_nat = 0.0
            tot_sse_ship = tot_tool_ship = 0.0
            tot_ref = tot_tref = 0.0
            worst_exp_tool = (0.0, "")
            worst_layer_tool = (0.0, 0)
            chosen: set[tuple[int, int]] = set()
            for l, rows in sorted(by_l.items()):
                # Normalize within layer (does not change sort order, kept explicit per spec)
                ordered = sorted(rows, key=lambda x: (float(x[key]), x["expert"]))
                dem = ordered[:k]
                l_tool_inc = 0.0
                for x in dem:
                    chosen.add((l, x["expert"]))
                    tot_sse_nat += x["dev_inc_sse_vs_nat"]
                    tot_tool_nat += x["dev_inc_tool_vs_nat"]
                    tot_sse_ship += x["dev_inc_sse_vs_ship"]
                    tot_tool_ship += x["dev_inc_tool_vs_ship"]
                    l_tool_inc += x["dev_inc_tool_vs_nat"]
                    if x["dev_inc_tool_vs_nat"] > worst_exp_tool[0]:
                        worst_exp_tool = (x["dev_inc_tool_vs_nat"], f"L{l:02d}e{x['expert']:03d}")
                if l_tool_inc > worst_layer_tool[0]:
                    worst_layer_tool = (l_tool_inc, l)
                for x in rows:
                    tot_ref += x["dev_gated_ref"]
                    tot_tref += x["dev_tool_ref"]
            sets_by_rule[rname] = chosen
            k_res[rname] = dict(
                inc_sse_vs_nat=round(tot_sse_nat, 3),
                inc_tool_vs_nat=round(tot_tool_nat, 3),
                inc_sse_vs_ship=round(tot_sse_ship, 3),
                inc_tool_vs_ship=round(tot_tool_ship, 3),
                inc_rms_nat_pct=round(100.0 * math.sqrt(max(0.0, tot_sse_nat) / tot_ref), 3),
                inc_tool_rms_nat_pct=round(100.0 * math.sqrt(max(0.0, tot_tool_nat) / tot_tref), 3),
                worst_expert_tool_inc=round(worst_exp_tool[0], 3),
                worst_expert_id=worst_exp_tool[1],
                worst_layer_tool_inc=round(worst_layer_tool[0], 3),
                worst_layer=worst_layer_tool[1],
            )
            print(
                f"  {rname:15s} | dSSE_nat={tot_sse_nat:7.2f} dTool_nat={tot_tool_nat:6.2f} "
                f"| dSSE_ship={tot_sse_ship:7.2f} dTool_ship={tot_tool_ship:6.2f} "
                f"| worst_exp={worst_exp_tool[1]}({worst_exp_tool[0]:.2f}) worst_L=L{worst_layer_tool[1]:02d}({worst_layer_tool[0]:.2f})"
            )

        # Set differences between g2 and pe
        diff_dom = len(sets_by_rule["fit_g2_dom"] ^ sets_by_rule["fit_pe_dom"]) // 2
        diff_raw = len(sets_by_rule["fit_g2_raw"] ^ sets_by_rule["fit_pe_raw"]) // 2
        k_res["set_swaps_dom"] = diff_dom
        k_res["set_swaps_raw"] = diff_raw
        print(f"  Set changes (g2 vs pe): dom={diff_dom}/{k*12} swapped ({100*diff_dom/(k*12):.1f}%), raw={diff_raw}/{k*12} swapped ({100*diff_raw/(k*12):.1f}%)")
        summary["by_k"][str(k)] = k_res

    # Per-layer breakdown at k=6 (dom-weighted g2 vs pe)
    print("\n=== Per-layer k=6 breakdown (fit_g2_dom vs fit_pe_dom, dev inc SSE vs fresh native) ===")
    for l, rows in sorted(by_l.items()):
        g_dem = sorted(rows, key=lambda x: (x["fit_g2_dom"], x["expert"]))[:6]
        p_dem = sorted(rows, key=lambda x: (x["fit_pe_dom"], x["expert"]))[:6]
        gs = sum(x["dev_inc_sse_vs_nat"] for x in g_dem)
        ps = sum(x["dev_inc_sse_vs_nat"] for x in p_dem)
        gt = sum(x["dev_inc_tool_vs_nat"] for x in g_dem)
        pt = sum(x["dev_inc_tool_vs_nat"] for x in p_dem)
        swaps = len({x["expert"] for x in g_dem} - {x["expert"] for x in p_dem})
        # Also report within-layer std/mean of fit_mean_y2 (how much output energy actually varies across experts!)
        y2s = np.array([x["fit_mean_y2"] for x in rows])
        cv = float(y2s.std() / max(1e-12, y2s.mean()))
        summary["layer_breakdown_k6"][f"L{l:02d}"] = dict(
            g2_sse=round(gs, 3), pe_sse=round(ps, 3),
            g2_tool=round(gt, 3), pe_tool=round(pt, 3),
            swaps=swaps, y2_cv=round(cv, 3),
        )
        print(
            f"  L{l:02d} (y2 CV={cv:.2f}, swaps={swaps}/6) | "
            f"dSSE: g2={gs:6.2f} vs pe={ps:6.2f} ({(ps/max(1e-9,gs)-1)*100:+5.1f}%) | "
            f"dTool: g2={gt:5.2f} vs pe={pt:5.2f} ({(pt/max(1e-9,gt)-1)*100:+5.1f}%)"
        )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved runs/gemini-energy/experts.csv & summary.json in {time.monotonic()-t0:.1f}s")


if __name__ == "__main__":
    main()
