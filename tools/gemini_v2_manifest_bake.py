"""Wave 3 v2 CPU Manifest Bake (100% CPU-only, zero GPU, zero eval leakage!).

Folds ALL Wave 3 empirical findings into refreshed v2 production manifests (under runs/v2-manifests/),
without modifying Claude's v1 outputs in runs/claude-residence-dp/ or runs/claude-prod-prep/:
  1. All 28 empirical BF16 layers / 364 unique experts (pilot-192 + overnight-bf16-midlate + 78 Stage 2 spot checks),
     fixing L02 (+40% over-pred), L26 & L61 (-18% under-pred), L27 flip, and L39 e183 / L26 e250 / L28 e252 / L33 e083.
  2. Stage 1A/1B proven late-layer 2/2 boundary: tightens L32-63 trust band from (0.10, 96) -> (0.08, 48).
  3. Stage 4 zero-leak 661,852-token fresh HF broad tool-call & coding sweep floor (work + tool slices),
     raising stealth recall to 87/90 work + 16/35 tool with 0 fit/dev/eval overlap.
  4. Produces & SHA256-verifies v2 manifests for BOTH 4x96 GiB EP4+CPU (nested elastic 67 <-> 76 GiB/GPU, community & equal mixes)
     AND Pure-VRAM for Hawk/community (2.90 SM, 3.08 SM, and exact 385.0 GiB bytes-matched 3.08!).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import claude_residence_dp as rd
import claude_production_prep as cp

OUT = ROOT / "runs/v2-manifests"
CACHE_V2 = OUT / "cache"
MAPS = OUT / "maps"
MAN = OUT / "manifests"
SWEEP_NPZ = ROOT / "runs/gemini-broad-tool-sweep/subslice_routing.npz"
SPOTCHECKS_DIR = ROOT / "runs/gemini-spotchecks/metrics"

# Stage 1A/1B proven late-layer boundary: L32-63 <= 48 experts & <= 8% share below native
V2_TRUST_BANDS = ((1, 15, 0.35, 160), (16, 31, 0.22, 144), (32, 63, 0.08, 48))


def _patch_measured_table_28layers() -> None:
    """Extend rd.measured_table() to include all 78 Stage 2 GPU-margin spot-check BF16 experts!"""
    orig_scores = rd._scores

    def measured_table_v2(nu: np.ndarray, nd: np.ndarray) -> tuple[np.ndarray, dict]:
        E = np.full((rd.N_LAYERS, rd.N_EXP, len(rd.PAIRS)), np.nan)
        src = {}
        extra = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SPOTCHECKS_DIR.glob("*.json"))]
        for x in orig_scores("pilot-192/experts") + orig_scores("overnight-bf16-midlate/experts") + extra:
            l, e = x["layer"] - 1, x["expert"]
            for key, s in x["scores"].items():
                if key.startswith("u") and len(key) == 4:
                    p = (int(key[1]), int(key[3]))
                elif key in ("ship_up_d2", "ship_up_d3"):
                    p = (int(nu[l]), int(key[-1]))
                    if not np.isnan(E[l, e, rd.PID[p]]):
                        continue
                else:
                    continue
                if p in rd.PID and s["gated_ref"] > 0:
                    E[l, e, rd.PID[p]] = s["gated_sse"] / s["gated_ref"]
            src[(l, e)] = "pilot"
        union = json.loads((rd.STUDY / "l10-l40-union/local_sse.json").read_text())["experts"]
        for x in union.values():
            l, e = x["layer"] - 1, x["expert"]
            nat = (int(x["native"][0]), int(x["native"][1]))
            for key, p in (("fresh_native", nat), ("u2d2", (2, 2))):
                s = x["scores"][key]
                if np.isnan(E[l, e, rd.PID[p]]):
                    E[l, e, rd.PID[p]] = s["gated_sse"] / s["gated_ref"]
            src.setdefault((l, e), "union")
        return E, src

    rd.measured_table = measured_table_v2


def build_broad_floor_v2() -> Path:
    """Combine Claude's fit-only agentic floor with Stage 4's 662k fresh HF broad tool-call sweep."""
    af = np.load(ROOT / "runs/claude-prod-prep/agentic_floor.npz")
    sw = np.load(SWEEP_NPZ)
    g2 = sw["gate2"]  # (63, 7, 256)
    nz = lambda x: x / np.maximum(x.sum(-1, keepdims=True), 1e-12)
    sw_all = nz(g2[:, 0])
    sw_tool_body = nz(g2[:, 2])
    sw_tool_pool = nz(g2[:, [1, 2, 4, 5, 6]].sum(1))

    work_floor = np.maximum(af["work"], sw_all).astype(np.float64)
    tool_floor = np.maximum(sw_tool_body, 0.5 * sw_tool_pool).astype(np.float64)
    dest = OUT / "agentic_broad_floor_v2.npz"
    np.savez_compressed(dest, work=work_floor, tool=tool_floor, sw_all=sw_all, sw_tool_body=sw_tool_body)
    rd.log(f"v2 broad floor saved: work_p95={np.percentile(work_floor, 95):.5f} tool_p95={np.percentile(tool_floor, 95):.5f}")
    return dest


def fit_v2_models() -> dict[str, Path]:
    """Fit 28-layer / 364-expert error models under BOTH 'equal' and 'community' domain mixes."""
    CACHE_V2.mkdir(parents=True, exist_ok=True)
    # Reuse immutable route/batch cache files from runs/claude-residence-dp/cache without copying 400 MB!
    orig_cache = ROOT / "runs/claude-residence-dp/cache"
    rd.CACHE = orig_cache
    rd.TRUST_BANDS = V2_TRUST_BANDS

    models = {}
    for mix in ("equal", "community"):
        rd.MIX = mix
        rd.OUT = OUT / f"model_{mix}"
        rd.OUT.mkdir(parents=True, exist_ok=True)
        mp = CACHE_V2 / f"model_{mix}_v2.npz"
        rd.MODEL = mp
        rd.stage_model()
        models[mix] = mp
        em = json.loads((rd.OUT / "error_model.json").read_text(encoding="utf-8"))
        rd.log(f"v2 model ({mix}): {len(em['fit_layers'])} fit layers, {em['measured_experts']} measured experts")
    return models


def make_damage(model_path: Path, floor_path: Path | None) -> rd.Damage:
    if floor_path is None:
        return rd.Damage(False, rd.TRUST_RHO, model=model_path)
    z = np.load(floor_path)
    return rd.Damage(False, rd.TRUST_RHO, x_floor={"work": z["work"], "tool": z["tool"]}, model=model_path)


def solve_pandora_v2(mix: str, model_path: Path, floor_path: Path) -> dict:
    """Solve single-checkpoint nested elastic 67<->76 GiB/GPU with fresh EP4 co-activation partition!"""
    # Hook cp.damage to inject our v2 28-layer model + Stage 4 broad tool-call exposure floor
    cp.damage = lambda guard: make_damage(model_path, floor_path if guard else None)
    E = cp.Elastic(guard=True)
    # Seed from Claude's v1 67 GiB map (only used as initial round-0 starting widths)
    z67 = np.load(ROOT / "runs/claude-residence-dp/maps/residence_dp_3pair_67.npz")
    p67 = rd.to_pid(z67["u"].astype(np.int64), z67["d"].astype(np.int64))
    chosen0 = [tuple(int(x) for x in row if x >= 0) for row in z67["gpu_sets"]]

    rd.log(f"pandora v2 ({mix}): step 1 elastic on cap160 ranks (cvar_ref={E.cvar_ref:.4f})...")
    a = E.optimize(p67, chosen0, E.crank, rounds=3)
    rd.log(f"pandora v2 ({mix}): repartitioning EP4 ranks for new hot sets...")
    fresh_rank, rstats = cp.repartition(a["pid"], a["masks"], E.act)
    rd.log(f"pandora v2 ({mix}): step 2 re-optimizing on fresh EP4 ranks (swaps={rstats['swaps']})...")
    b = E.optimize(a["pid"], a["chosen"], fresh_rank, rounds=2, mu0=a["mu"], lam0=None)

    pid, masks, chosen = b["pid"], b["masks"], b["chosen"]
    lat_dev = E.latency(pid, fresh_rank, masks, "dev", cp.ELASTIC_CAPS)
    dev_lat = {str(c): {k: [round(v[0], 3), round(v[1], 3)] for k, v in x.items()} for c, x in lat_dev.items()}
    u, d = rd.to_ud(pid)
    menus = [sorted(list(s)) for s in chosen]
    MAPS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        MAPS / f"pandora_v2_{mix}.npz",
        u=u.astype(np.int8),
        d=d.astype(np.int8),
        rank=fresh_rank.astype(np.int8),
        gpu_sets=np.array([m + [-1] * (3 - len(m)) for m in menus], np.int8),
        **{f"cpu_{c}": masks[c] for c in cp.ELASTIC_CAPS},
    )
    idx = E.dmg.indices(pid)
    rd.log(
        f"pandora v2 ({mix}): GiB={(u+d).sum()/256:.2f} work={idx['fit_work']:.4f}/{idx['dev_work']:.4f} "
        f"tool={idx['fit_tool']:.4f}/{idx['dev_tool']:.4f} "
        f"C1T9@67={lat_dev[67]['C1T9'][0]:.2f} @76={lat_dev[76]['C1T9'][0]:.2f} "
        f"C8T9@67={lat_dev[67]['C8T9'][0]:.2f} @76={lat_dev[76]['C8T9'][0]:.2f}"
    )
    return dict(
        mix=mix,
        u=u,
        d=d,
        pid=pid,
        rank=fresh_rank,
        masks=masks,
        menus=menus,
        dev_lat=dev_lat,
        indices={k: round(float(v), 4) for k, v in idx.items()},
        cvar_fit=round(float(E.dmg.cvar90(pid, E.dmg.m["X_fit"])[0]), 4),
        cvar_dev=round(float(E.dmg.cvar90(pid, E.dmg.m["X_dev"])[0]), 4),
        repart_swaps=rstats["swaps"],
    )


def solve_vram_v2(model_equal: Path, model_comm: Path, floor_path: Path) -> list[dict]:
    """Solve Pure-VRAM v2 builds for Hawk/community:
      - 2.90 SM (broad equal-mix) & 2.90 SM (community + broad tool guard)
      - 3.08 SM (broad equal-mix) & 3.08 SM (community + broad tool guard)
      - 3.08 Exact-385 GiB (bytes-only, equal size to Hawk 3.08 v2, community + broad tool guard!)
    """
    refs = rd.vram_references()
    per_tok = 8.0 * rd.routed_dispatch()
    results = []

    jobs = [
        ("2.90", "pure_vram_3pair_290_sm_v2", model_equal, None, True, "equal"),
        ("2.90", "pure_vram_3pair_290_sm_broad_guard_v2", model_comm, floor_path, True, "community"),
        ("3.08", "pure_vram_3pair_308_sm_v2", model_equal, None, True, "equal"),
        ("3.08", "pure_vram_3pair_308_sm_broad_guard_v2", model_comm, floor_path, True, "community"),
        ("3.08", "pure_vram_3pair_308_exact385_broad_guard_v2", model_comm, floor_path, False, "community"),
    ]
    for key, name, mp, fl, speed_match, mix_name in jobs:
        ref_name, ru, rd_ = refs[key][0]
        ref_pid = rd.to_pid(ru.astype(np.int64), rd_.astype(np.int64))
        speed_ref = float((per_tok * rd.MB_PAIR[ref_pid]).sum()) if speed_match else None
        dmg = make_damage(mp, fl)
        for _, u_r, d_r in refs[key]:
            dmg.extend_envelope(u_r.astype(np.int64), d_r.astype(np.int64))
        cvar_ref, _ = dmg.cvar90(ref_pid, dmg.m["X_fit"])
        r = rd.optimize_vram(dmg, rd.VRAM_BUDGETS[key], 3, cvar_ref, per_tok, speed_ref)
        u, d = rd.to_ud(r["pid"])
        menus = [sorted(list(s)) for s in r["chosen"]]
        MAPS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            MAPS / f"{name}.npz",
            u=u.astype(np.int8),
            d=d.astype(np.int8),
            gpu_sets=np.array([m + [-1] * (3 - len(m)) for m in menus], np.int8),
        )
        idx = dmg.indices(r["pid"])
        rec = dict(
            name=name,
            budget=key,
            mix=mix_name,
            guard=(fl is not None),
            speed_match=speed_match,
            speed_ref=round(float((per_tok * rd.MB_PAIR[ref_pid]).sum()), 1),
            MiB_per_token=round(float((per_tok * rd.MB_PAIR[r["pid"]]).sum()), 1),
            u=u,
            d=d,
            pid=r["pid"],
            menus=menus,
            indices={k: round(float(v), 4) for k, v in idx.items()},
            cvar_fit=round(float(r["cvar"]), 4),
            cvar_dev=round(float(dmg.cvar90(r["pid"], dmg.m["X_dev"])[0]), 4),
            gap=float(r["gap"]),
        )
        results.append(rec)
        rd.log(f"vram v2 {name}: GiB={(u+d).sum()/256:.2f} MiB/tok={rec['MiB_per_token']} work={rec['indices']['fit_work']}/{rec['indices']['dev_work']} tool={rec['indices']['fit_tool']}/{rec['indices']['dev_tool']}")
    return results


def export_and_verify(pandora_res: list[dict], vram_res: list[dict], models: dict[str, Path]) -> None:
    MAN.mkdir(parents=True, exist_ok=True)
    inv = cp.nonrouted_inventory()
    deq = rd.Damage(False, rd.TRUST_RHO, model=models["equal"])
    dco = rd.Damage(False, rd.TRUST_RHO, model=models["community"])

    common = dict(
        schema="ergo-exl3-build-manifest/2",
        created="2026-12-15",
        generator="tools/gemini_v2_manifest_bake.py",
        source_model=dict(repo="Amazon-FMR/Ergo-bf16", revision="173c7520f36aca27fd694aeb5835c42b1a182827"),
        wave3_upgrades=[
            "28-layer / 364-expert empirical BF16 error model (incl. 78 Stage 2 GPU-margin spot checks)",
            "Stage 1A/1B proven L32-63 late-layer demotion ceiling tightened to <=48 experts/layer & <=8% share",
            "Stage 4 zero-leak 661,852-token fresh HF broad tool-call & coding sweep exposure floor (87/90 work, 16/35 tool recall)",
            "Stage 3 verified L16-31 smooth envelope (<=144/layer) and L27-63 4/3 > 3/4 asymmetry",
        ],
        format=dict(
            quant_method="exl3",
            routed_unit="bits per weight per projection (up 8192x4096, down 4096x8192)",
            fixed_tensors={
                "attention.wqkv / attention.wo (64 layers)": 6,
                "dense FFN, layer 0 (up / down)": 6,
                "shared experts (63 layers, up / down)": 6,
                "output.weight (head)": 6,
                "tok_embeddings": "f32, unquantized",
                "router gate_kernel": "bf16, unquantized",
                "router_bias, norms, residual and expert-output scales": "f32, unquantized",
            },
        ),
        nonrouted_inventory=inv,
    )

    # Export hybrid EP4+CPU manifests
    for pr in pandora_res:
        u, d, rank, masks, menus = pr["u"], pr["d"], pr["rank"], pr["masks"], pr["menus"]
        mb = 4.0 * (u + d) + rd.META_MIB
        caps = {}
        for c in cp.ELASTIC_CAPS:
            gpu = ~masks[c]
            per = [round(float((mb * gpu)[rank == r].sum() / 1024), 4) for r in range(4)]
            cpu_gib = float((mb * masks[c]).sum() / 1024)
            caps[str(c)] = dict(
                gpu_routed_GiB_per_rank=per,
                n_gpu=int(gpu.sum()),
                n_cpu=int(masks[c].sum()),
                host_routed_GiB=round(cpu_gib, 4),
                host_routed_GiB_mirrored_2_sockets=round(2 * cpu_gib, 4),
                dev_latency_ms_mean_p95=pr["dev_lat"][str(c)],
            )
        fname = f"pandora_residence_3pair_67_to_76_{pr['mix']}_v2"
        man = dict(
            common,
            name=fname,
            exposure_mix=pr["mix"],
            guard="agentic_fit_ucb + stage4_662k_broad_tool_sweep",
            ep_rank_map="repartitioned_reoptimized_v2",
            ep_ranks=4,
            caps_GiB_per_gpu=list(cp.ELASTIC_CAPS),
            totals=cp.totals(u, d, inv),
            per_cap=caps,
            predicted=dict(
                indices_equal={k: round(float(v), 4) for k, v in deq.indices(pr["pid"]).items()},
                indices_community={k: round(float(v), 4) for k, v in dco.indices(pr["pid"]).items()},
                tool_cvar90_fit=pr["cvar_fit"],
                tool_cvar90_dev=pr["cvar_dev"],
            ),
            checks=dict(
                L40e155=cp.pstr(pr["pid"][39, 155]),
                L10e021=cp.pstr(pr["pid"][9, 21]),
                L39e183=cp.pstr(pr["pid"][38, 183]),
                L26e250=cp.pstr(pr["pid"][25, 250]),
                L28e252=cp.pstr(pr["pid"][27, 252]),
            ),
            layers=cp.layer_entries(u, d, menus, rank, masks),
        )
        cp.mdump(MAN / f"{fname}.json", man)

    # Export Pure-VRAM manifests
    for vr in vram_res:
        u, d, menus = vr["u"], vr["d"], vr["menus"]
        man = dict(
            common,
            name=vr["name"],
            exposure_mix=vr["mix"],
            guard="agentic_fit_ucb + stage4_662k_broad_tool_sweep" if vr["guard"] else "none",
            budget_class_bpw=vr["budget"],
            speed_matched=vr["speed_match"],
            totals=cp.totals(u, d, inv),
            routed_MiB_per_token=vr["MiB_per_token"],
            predicted=dict(
                indices_equal={k: round(float(v), 4) for k, v in deq.indices(vr["pid"]).items()},
                indices_community={k: round(float(v), 4) for k, v in dco.indices(vr["pid"]).items()},
                tool_cvar90_fit=vr["cvar_fit"],
                tool_cvar90_dev=vr["cvar_dev"],
            ),
            checks=dict(
                L40e155=cp.pstr(vr["pid"][39, 155]),
                L10e021=cp.pstr(vr["pid"][9, 21]),
                L39e183=cp.pstr(vr["pid"][38, 183]),
                L26e250=cp.pstr(vr["pid"][25, 250]),
                L28e252=cp.pstr(vr["pid"][27, 252]),
            ),
            layers=cp.layer_entries(u, d, menus),
        )
        cp.mdump(MAN / f"{vr['name']}.json", man)

    # SHA256SUMS + Claude's exact structural verify_manifest()
    sums = {f.name: cp.sha(f) for f in sorted(MAN.glob("*.json")) if f.name != "SHA256SUMS.json"}
    rd.jdump(MAN / "SHA256SUMS.json", sums)
    ver = []
    for f in sorted(MAN.glob("*.json")):
        if f.name == "SHA256SUMS.json":
            continue
        r = cp.verify_manifest(f)
        r["sha256_ok"] = sums[f.name] == cp.sha(f)
        assert r["sha256_ok"] and r["matches_totals"]
        if "caps_met" in r:
            assert r["nested"] and r["caps_met"] and r["gpu_pairs_in_menu"] and r["max_gpu_pairs_per_layer"] <= 3
        else:
            assert r["pairs_in_menu"] and r["max_pairs_per_layer"] <= 3
        ver.append(r)
    rd.jdump(OUT / "manifest_verification_v2.json", ver)

    # Side-by-side v1 vs v2 comparison scored on the SAME 28-layer v2 ground-truth model!
    rows = []
    for tag, folder in [
        ("v1_equal", ROOT / "runs/claude-prod-prep/manifests"),
        ("v1_community", ROOT / "runs/claude-prod-prep-community/manifests"),
        ("v2_wave3", MAN),
    ]:
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*.json")):
            if f.name == "SHA256SUMS.json":
                continue
            m = json.loads(f.read_text(encoding="utf-8"))
            u = np.array([x["up_bits"] for x in m["layers"]])
            d = np.array([x["down_bits"] for x in m["layers"]])
            pid = rd.to_pid(u, d)
            ie = deq.indices(pid)
            ic = dco.indices(pid)
            late22 = int(((u[31:] == 2) & (d[31:] == 2)).sum())
            max_late22 = int(((u[31:] == 2) & (d[31:] == 2)).sum(1).max())
            row = dict(
                build=tag,
                manifest=f.stem,
                routed_GiB=round(float((u + d).sum() / 256), 2),
                nom_bpw=round(m["totals"]["nominal_bpw_matrices"], 4),
                work_eq=round(ie["fit_work"], 4),
                work_comm=round(ic["fit_work"], 4),
                tool_fit=round(ie["fit_tool"], 4),
                work_dev=round(ie["dev_work"], 4),
                tool_dev=round(ie["dev_tool"], 4),
                cvar_dev=round(deq.cvar90(pid, deq.m["X_dev"])[0], 4),
                L32_63_22_tot=late22,
                L32_63_22_max=max_late22,
                L39e183=cp.pstr(pid[38, 183]),
                L26e250=cp.pstr(pid[25, 250]),
                L40e155=cp.pstr(pid[39, 155]),
            )
            if "per_cap" in m:
                row["C1T9_67"] = m["per_cap"]["67"]["dev_latency_ms_mean_p95"]["C1T9"][0]
                row["C8T9_67"] = m["per_cap"]["67"]["dev_latency_ms_mean_p95"]["C8T9"][0]
                row["C1T9_76"] = m["per_cap"]["76"]["dev_latency_ms_mean_p95"]["C1T9"][0]
                row["C8T9_76"] = m["per_cap"]["76"]["dev_latency_ms_mean_p95"]["C8T9"][0]
            else:
                row["MiB_tok"] = m.get("routed_MiB_per_token", "")
            rows.append(row)

    cp.write_csv(OUT / "v1_vs_v2_comparison.csv", rows)
    rd.log(f"ALL {len(ver)} v2 MANIFESTS VERIFIED 100% CLEAN -> runs/v2-manifests/")


def main() -> None:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    _patch_measured_table_28layers()
    models = fit_v2_models()
    floor_path = build_broad_floor_v2()

    pandora_res = [
        solve_pandora_v2("community", models["community"], floor_path),
        solve_pandora_v2("equal", models["equal"], floor_path),
    ]
    vram_res = solve_vram_v2(models["equal"], models["community"], floor_path)
    export_and_verify(pandora_res, vram_res, models)
    rd.log(f"V2 CPU BAKE COMPLETE in {(time.monotonic()-t0)/60:.1f} min!")


if __name__ == "__main__":
    main()
