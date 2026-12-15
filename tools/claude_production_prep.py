"""CPU-only production prep for the Ergo EXL3 builds: 4x96 GiB EP4+CPU residence (nested elastic) and pure VRAM.

Stages (all outputs under runs/claude-prod-prep/):
  router     63-layer BF16-teacher router margins on the dev panel (selection score sigmoid(z) + router_bias,
             8th selected minus best unselected, teacher full-precision top-8 as truth), overall and on
             tool tokens; calibrated against Gemini's measured 3.25-vs-teacher top-8 overlap (19 layers)
  guard      the 90 work / 35 tool unmeasured fit-cold / dev-hot experts; candidate fit-only guard rules
             scored on them; the agentic deployment-mix exposure floor (fit rows only, zero leak)
  vram       pure-VRAM 3-pair speed-matched schedules at 2.90 and 3.08, with and without the floor
  elastic    nested elastic EP4+CPU build: ONE width map for every cap, nested residence 67 > 68 > 72 > 76
             GiB/GPU, <= 3 GPU pairs per layer at every cap; cap160 ranks vs a fresh EP4 co-activation
             anti-affinity partition; with and without the floor
  audit      thin-margin demotion audit and cold-hot classification across all candidate schedules
  manifests  build manifests (JSON) for the EP4+CPU elastic build and the two pure-VRAM builds (broad mix under
             the plain names, agentic-guard variants alongside), plus SHA256SUMS.json
  verify     re-derive sizes, nesting, per-rank caps and pair menus from the manifest JSON alone
  compare    score this run's manifests and the equal-mix ones under both exposure mixes and dev

--mix community uses the 50 agentic / 35 code / 12 knowledge / 3 languages work exposure (run
claude_residence_dp.py model/optimize/vram with the same --mix first); outputs go to
runs/claude-prod-prep-community/.

CPU only: numpy, no torch, no GPU calls. Reads the BF16 teacher router cache (dev panel), the 3.25 pack's
router_bias, the residence-DP cache/maps, fit routes and the BF16 checkpoint headers. Never opens
ergo_calib_corpus/v2/eval. Writes only to runs/claude-prod-prep/.

    .\\venvs\\ergo-route\\Scripts\\python.exe tools\\claude_production_prep.py all
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import csv
import hashlib
import heapq
import itertools
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import claude_residence_dp as rd  # noqa: E402

from claude_residence_dp import (CACHE, GPU_BW, MB_PAIR, META_MIB, N_EXP, N_LAYERS, PAIRS, PD, PID, PU,  # noqa: E402
                                 SOCK_BW, TRUST_RHO, jdump, log, native_pairs, to_pid, to_ud)

OUT = ROOT / "runs/claude-prod-prep"
MAPS = OUT / "maps"
MAN = OUT / "manifests"
TEACHER = Path("cache/ergo-bf16-teacher-dev/router")
HEADERS = Path("cache/ergo-bf16-teacher-dev/cache/headers")
PACK = ROOT / "models/Ergo-EXL3-3.25bpw-HawkBearPig"
TOOL_MASK = ROOT / "runs/depth-a/tool.npy"
CEILING = ROOT / "runs/gemini-bf16-checks/router_ceiling_19layers.json"
for _p in (TEACHER, PACK, TOOL_MASK, CACHE):
    assert "eval" not in _p.parts, "never read the sealed eval split"

ELASTIC_CAPS = (67, 68, 72, 76)
AGENTIC = ("agentic_coding", "agentic_tool_use", "codex", "omp")     # Primary agentic deployment workload
THIN = 0.002            # selection-score margin below which BF16-cached logits cannot resolve the order
N_THIN_LAYERS = 10
FIXED_BITS = 6          # attention, dense layer 0, shared experts, output head


def pstr(p: int) -> str:
    return f"{PAIRS[p][0]}/{PAIRS[p][1]}"


def read_st(path: Path, names: set[str] | None = None) -> dict[str, np.ndarray]:
    """Minimal safetensors reader (BF16 -> float32) so no torch import is needed."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        head = json.loads(fh.read(n))
    mm = np.memmap(path, np.uint8, "r", offset=8 + n)
    out = {}
    for k, v in head.items():
        if k == "__metadata__" or (names is not None and k not in names):
            continue
        a, b = v["data_offsets"]
        raw = mm[a:b]
        if v["dtype"] == "BF16":
            arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            arr = np.frombuffer(raw, {"F32": np.float32, "U8": np.uint8, "F16": np.float16}[v["dtype"]])
        out[k] = arr.reshape(v["shape"])
    return out


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n", restval="")
        w.writeheader()
        w.writerows(rows)


def rank_desc(x: np.ndarray) -> np.ndarray:
    """1 = largest, per row of the last axis."""
    return (-x).argsort(-1, kind="stable").argsort(-1, kind="stable") + 1


# ------------------------------------------------------------------------------------------ router
def erfc(x: np.ndarray) -> np.ndarray:
    """Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7), for x >= 0."""
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return poly * np.exp(-x * x)


def flip_rate(q: np.ndarray, sigma: float) -> float:
    """Calibrated boundary-swap model: P(8th/9th swap) = P(N(0, 2 sigma^2) > margin), averaged over tokens
    (q = margin quantiles, clipped at 0). Calibrated so that it equals the measured top-8 mismatch."""
    if sigma <= 0:
        return 0.0
    return float(0.5 * erfc(q / (2.0 * sigma)).mean())


def fit_sigma(q: np.ndarray, target: float) -> float:
    lo, hi = 1e-7, 1.0
    for _ in range(60):
        mid = float(np.sqrt(lo * hi))
        lo, hi = (mid, hi) if flip_rate(q, mid) < target else (lo, mid)
    return hi


def stage_router() -> None:
    tool = np.load(TOOL_MASK)
    ceiling = {r["layer"]: r for r in json.loads(CEILING.read_text())} if CEILING.exists() else {}
    rows, hist = [], []
    edges = np.concatenate([[-1.0], np.linspace(0, 0.05, 101), [1.0]])
    margins = np.zeros((N_LAYERS, len(tool)), np.float32)
    for l in range(1, N_LAYERS + 1):
        T = read_st(TEACHER / f"layer-{l:02d}.safetensors")
        z, idx = T["logits"], T["idx"].astype(np.int64)
        assert z.shape == (len(tool), N_EXP)
        b = read_st(PACK / f"layer-{l:03d}.safetensors",
                    {f"layers.{l}.feed_forward.router_bias"})[f"layers.{l}.feed_forward.router_bias"]
        s = 1.0 / (1.0 + np.exp(-z)) + b[None, :]
        sel = np.zeros_like(s, bool)
        np.put_along_axis(sel, idx, True, 1)
        s_in = np.where(sel, s, np.inf).min(1)
        s_out = np.where(sel, -np.inf, s).max(1)
        m = s_in - s_out                                     # < 0 only through BF16 rounding of the cache
        e8 = np.where(sel, s, np.inf).argmin(1)
        e9 = np.where(sel, -np.inf, s).argmax(1)
        zgap = z[np.arange(len(z)), e8] - z[np.arange(len(z)), e9]
        repro = float(np.mean(np.sort(np.argpartition(-s, 8, 1)[:, :8], 1) == np.sort(idx, 1)))
        margins[l - 1] = m
        row = dict(layer=l, tokens=len(m), bias_min=float(b.min()), bias_max=float(b.max()),
                   bf16_repro_elementwise=round(repro, 5))
        for name, mask in (("all", slice(None)), ("tool", tool)):
            mm = m[mask]
            row.update({f"{name}_q10": float(np.percentile(mm, 10)), f"{name}_median": float(np.median(mm)),
                        f"{name}_q90": float(np.percentile(mm, 90)),
                        f"{name}_frac_below_{THIN}": float(np.mean(mm < THIN)),
                        f"{name}_frac_below_0.005": float(np.mean(mm < 0.005))})
        row["all_raw_logit_gap_median"] = float(np.median(zgap))
        row["all_raw_logit_gap_frac_negative"] = float(np.mean(zgap < 0))
        if l in ceiling:
            row["measured_325_top8_overlap"] = ceiling[l]["base_ov"]
        rows.append(row)
        hist.append(np.histogram(m, edges)[0])
        log(f"router L{l}: median {row['all_median']:.4f} thin {row[f'all_frac_below_{THIN}']:.3f} "
            f"tool thin {row[f'tool_frac_below_{THIN}']:.3f}")
    # Calibrated flip model: fit the effective router-score noise sigma_L that reproduces Gemini's measured
    # 3.25-vs-teacher top-8 mismatch at the 19 captured layers, interpolate sigma over depth, and define
    # vulnerability as the extra mismatch from +10% sigma (i.e. +21% upstream error power).
    qs = np.quantile(np.clip(margins, 0, None), np.linspace(0.0005, 0.9995, 2000), axis=1).T     # (63, 2000)
    meas = {l: 1 - ceiling[l]["base_ov"] for l in ceiling}
    sig_m = {l: fit_sigma(qs[l - 1], meas[l]) for l in sorted(meas)}
    lay_arr = np.array(sorted(sig_m), float)
    sigma = np.interp(np.arange(1, N_LAYERS + 1), lay_arr, [sig_m[int(l)] for l in lay_arr])
    for i, r in enumerate(rows):
        r["sigma_fit_or_interp"] = float(sigma[i])
        r["sigma_source"] = "fit" if (i + 1) in sig_m else "interpolated"
        r["pred_325_mismatch"] = flip_rate(qs[i], sigma[i])
        r["flip_sensitivity_pp_per_10pct_sigma"] = 100 * (flip_rate(qs[i], 1.1 * sigma[i]) - flip_rate(qs[i], sigma[i]))
    sens = np.array([r["flip_sensitivity_pp_per_10pct_sigma"] for r in rows])
    for r, v in zip(rows, rank_desc(sens[None])[0]):
        r["vulnerability_rank"] = int(v)
    np.savez_compressed(OUT / "flip_model.npz", quantiles=qs, sigma=sigma)
    write_csv(OUT / "router_margins.csv", rows)
    np.savez_compressed(OUT / "router_margins.npz", margins=margins, hist=np.array(hist), edges=edges)

    # Calibration: does the teacher thin-margin fraction predict the measured 3.25 top-8 mismatch?
    cal = {}
    lays = [r for r in rows if "measured_325_top8_overlap" in r]
    if len(lays) >= 5:
        y = np.array([1 - r["measured_325_top8_overlap"] for r in lays])
        for k in ("all_median", f"all_frac_below_{THIN}", "all_frac_below_0.005", "all_q10"):
            x = np.array([r[k] for r in lays])
            cal[k] = float(np.corrcoef(rank_desc(x[None])[0], rank_desc(y[None])[0])[0, 1])
        cal["layers"] = [r["layer"] for r in lays]
        cal["mismatch_pct"] = [round(100 * (1 - r["measured_325_top8_overlap"]), 3) for r in lays]
    thin_layers = [int(r["layer"]) for r in sorted(rows, key=lambda r: -r[f"all_frac_below_{THIN}"])[:N_THIN_LAYERS]]
    vulnerable = [int(r["layer"]) for r in sorted(rows, key=lambda r: r["vulnerability_rank"])[:N_THIN_LAYERS]]
    if lay_arr.size:
        d_ = lay_arr
        y_ = np.array([meas[int(l)] for l in lay_arr])
        cal["depth"] = float(np.corrcoef(rank_desc(d_[None])[0], rank_desc(y_[None])[0])[0, 1])
        res_ = np.log(y_) - np.polyval(np.polyfit(np.log(d_), np.log(y_), 2), np.log(d_))
        th_ = np.array([rows[int(l) - 1][f"all_frac_below_{THIN}"] for l in lay_arr])
        cal["thin_vs_residual_after_depth"] = float(np.corrcoef(rank_desc(th_[None])[0], rank_desc(res_[None])[0])[0, 1])
    jdump(OUT / "router_summary.json", dict(
        flip_model=("sigma_L fitted so P(N(0,2 sigma^2) > margin) equals the measured 3.25 top-8 mismatch at the 19 "
                    "captured layers, interpolated linearly in depth; vulnerability = mismatch gained from +10% sigma"),
        vulnerable_layers=vulnerable,
        definition=("margin = min selected score - max unselected score, score = sigmoid(logit) + router_bias, "
                    "teacher full-precision top-8 ids as truth; BF16-cached logits resolve ~0.001-0.002"),
        thin_threshold=THIN, thin_layers=thin_layers,
        spearman_vs_measured_325_mismatch=cal,
        overall=dict(median=float(np.median(margins)), frac_thin=float(np.mean(margins < THIN)),
                     tool_frac_thin=float(np.mean(margins[:, tool] < THIN)),
                     nontool_frac_thin=float(np.mean(margins[:, ~tool] < THIN)))))
    log(f"router: thinnest layers {thin_layers}; calibration {cal}")


# ------------------------------------------------------------------------------------------- guard
def set_mix(mix: str) -> None:
    """Exposure mixture for the whole run; outputs go to runs/claude-prod-prep[-<mix>]."""
    global OUT, MAPS, MAN
    rd.set_mix(mix)
    OUT = ROOT / ("runs/claude-prod-prep" if mix == "equal" else f"runs/claude-prod-prep-{mix}")
    MAPS, MAN = OUT / "maps", OUT / "manifests"


def coldhot_sets() -> dict[str, np.ndarray]:
    """The original blind spot: ranked >128 by EQUAL-domain fit exposure, top-16 on dev (whatever the run's mix)."""
    m = np.load(rd.model_path("equal"))
    return {s: (rank_desc(m[f"x_{s}"]) > 128) & (rank_desc(m[f"xd_{s}"]) <= 16) & ~m["measured"]
            for s in ("work", "tool")}


def fit_rows():
    rows = np.load(CACHE / "rows.npz")
    fit = np.flatnonzero(rows["role"] == 0)
    gw = np.load(CACHE / "g_work.npy", mmap_mode="r")
    gt = np.load(CACHE / "g_tool.npy", mmap_mode="r")
    return (fit, rows["domain"][fit].astype(str), rows["group"][fit].astype(str), rows["length"][fit],
            rows["n_tool"][fit], np.asarray(gw[fit], np.float64), np.asarray(gt[fit], np.float64),
            [str(x) for x in rows["labels"]])


def nz(S: np.ndarray) -> np.ndarray:
    return S / np.maximum(S.sum(-1, keepdims=True), 1e-30)


def stage_guard() -> None:
    target = coldhot_sets()
    fit, dom, grp, length, ntool, GW, GT, labels = fit_rows()
    m = np.load(rd.model_path("equal"))
    ag = np.isin(dom, AGENTIC)
    Dw = np.stack([nz(GW[dom == d].sum(0)) for d in labels])
    Dt = np.stack([nz(GT[dom == d].sum(0)) for d in labels if GT[dom == d].sum() > 0])
    Aw, At = nz(GW[ag].sum(0)), nz(GT[ag].sum(0))
    agl = ag & (length >= 2048)
    Rw = nz(GW[agl]).astype(np.float32)
    big = length >= 2048
    Rall = nz(GW[big]).astype(np.float32)
    rules = {
        "equal-domain fit UCB rank<=16 (current)": (rank_desc(m["x_work_ucb"]) <= 16, rank_desc(m["x_tool_ucb"]) <= 16),
        "domain-max rank<=16 (any of 38 fit domains)": (rank_desc(Dw.max(0)) <= 16, rank_desc(Dt.max(0)) <= 16),
        "domain-max rank<=32": (rank_desc(Dw.max(0)) <= 32, rank_desc(Dt.max(0)) <= 32),
        "cross-domain CV>=2 and domain-max rank<=32": (((Dw.std(0) / np.maximum(Dw.mean(0), 1e-12)) >= 2) &
                                                      (rank_desc(Dw.max(0)) <= 32), np.zeros((N_LAYERS, N_EXP), bool)),
        "session-max rank<=8 (fit rows >= 2048 tokens)": ((rank_desc(Rall) <= 8).any(0), np.zeros((N_LAYERS, N_EXP), bool)),
        "agentic pooled rank<=16": (rank_desc(Aw) <= 16, rank_desc(At) <= 16),
        "agentic pooled rank<=32": (rank_desc(Aw) <= 32, rank_desc(At) <= 32),
        "agentic long-session q90 rank<=16": (rank_desc(np.percentile(Rw, 90, 0)) <= 16, np.zeros((N_LAYERS, N_EXP), bool)),
    }
    out = []
    for name, (fw, ft) in rules.items():
        out.append(dict(rule=name, work_recall=int((fw & target["work"]).sum()), work_targets=int(target["work"].sum()),
                        work_flags_per_layer=round(float(fw.sum() / N_LAYERS), 1),
                        tool_recall=int((ft & target["tool"]).sum()), tool_targets=int(target["tool"].sum()),
                        tool_flags_per_layer=round(float(ft.sum() / N_LAYERS), 1)))
    write_csv(OUT / "guard_rules.csv", out)

    # The adopted floor: agentic deployment-mix work exposure, 95th pct of a source-group bootstrap
    # (fit rows in the four agentic domains only). Tool exposure is already pooled over fit tool spans.
    rng = np.random.default_rng(20261215)
    sel = np.flatnonzero(ag)
    gids, inv = np.unique(grp[sel], return_inverse=True)
    B = 200
    boot = np.empty((B, N_LAYERS, N_EXP), np.float32)
    for i in range(B):
        cnt = np.bincount(rng.integers(0, len(gids), len(gids)), minlength=len(gids))[inv]
        boot[i] = nz(np.tensordot(cnt.astype(np.float64), GW[sel], 1))
    floor = np.maximum(np.percentile(boot, 95, axis=0), Aw)
    np.savez_compressed(OUT / "agentic_floor.npz", work=floor, point=Aw, rows=int(len(sel)), groups=int(len(gids)))
    log(f"guard: {len(sel)} agentic fit rows / {len(gids)} groups; rules -> guard_rules.csv")
    for r in out:
        log(f"  {r['rule']:46s} work {r['work_recall']}/{r['work_targets']} ({r['work_flags_per_layer']}/layer)  "
            f"tool {r['tool_recall']}/{r['tool_targets']} ({r['tool_flags_per_layer']}/layer)")


def damage(guard: bool) -> rd.Damage:
    if not guard:
        return rd.Damage(False, TRUST_RHO)
    z = np.load(OUT / "agentic_floor.npz")
    return rd.Damage(False, TRUST_RHO, x_floor={"work": z["work"]})


# -------------------------------------------------------------------------------------------- vram
def stage_vram() -> None:
    refs = rd.vram_references()
    per_tok = 8.0 * rd.routed_dispatch()
    rows = []
    for key in ("2.90", "3.08"):
        ref_name, ru, rd_ = refs[key][0]
        ref_pid = to_pid(ru.astype(np.int64), rd_.astype(np.int64))
        speed_ref = float((per_tok * MB_PAIR[ref_pid]).sum())
        for guard in (False, True):
            dmg = damage(guard)
            for _, u, d in refs[key]:
                dmg.extend_envelope(u.astype(np.int64), d.astype(np.int64))
            cvar_ref, _ = dmg.cvar90(ref_pid, dmg.m["X_fit"])
            r = rd.optimize_vram(dmg, rd.VRAM_BUDGETS[key], 3, cvar_ref, per_tok, speed_ref)
            u, d = to_ud(r["pid"])
            name = f"vram_3pair_sm{'_guard' if guard else ''}_{key}"
            MAPS.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(MAPS / f"{name}.npz", u=u.astype(np.int8), d=d.astype(np.int8),
                                gpu_sets=np.array([list(s) + [-1] * (3 - len(s)) for s in r["chosen"]], np.int8))
            rows.append(dict(name=name, budget=key, guard=guard, cvar=r["cvar"], cvar_ref=cvar_ref,
                             cvar_met=r["cvar_met"], MiB_per_token=r["speed"], ref=speed_ref, gap=r["gap"]))
            log(f"vram {name}: cvar {r['cvar']:.4f} (ref {cvar_ref:.4f}) MiB/tok {r['speed']:.1f} gap {r['gap']:.1e}")
    jdump(OUT / "vram_log.json", rows)


# ----------------------------------------------------------------------------------------- elastic
def nested_place(rank, mb, act, dec, caps, pinned) -> dict[int, np.ndarray]:
    """gemini_test2_cpu.build_nested_cost with experts pinned to the CPU (pair outside the layer's GPU
    menu): evict by CPU/GPU pressure from the largest cap down, so CPU sets are nested by construction."""
    host = act * mb * 2**20 / 9e5
    device = act * mb * 2**20 / 1.5e6
    cpu = pinned.copy()
    room = [float(mb[(rank == r) & ~cpu].sum()) for r in range(4)]
    masks = {}
    for cap in sorted(caps, reverse=True):
        for r in range(4):
            orders, queue = [], []
            for l in range(N_LAYERS):
                eligible = np.flatnonzero((rank[l] == r) & ~cpu[l])
                order = eligible[np.maximum(host[l, eligible], dec[l, eligible]).argsort(kind="stable")]
                orders.append(order)
                if not len(order):
                    continue
                h = (host[l] * cpu[l]).sum() + host[l, order].cumsum()
                dd = (dec[l] * cpu[l]).sum() + dec[l, order].cumsum()
                g = ((device[l] * ~cpu[l]).sum() - device[l, order].cumsum()) / 4.0
                pressure = np.maximum(dd, h) / np.maximum(g, 0.001)
                heapq.heappush(queue, (float(pressure[0]), l, 0, pressure))
            while room[r] > 1024.0 * cap and queue:
                _, l, j, pressure = heapq.heappop(queue)
                e = int(orders[l][j])
                cpu[l, e] = True
                room[r] -= float(mb[l, e])
                if j + 1 < len(pressure):
                    heapq.heappush(queue, (float(pressure[j + 1]), l, j + 1, pressure))
        masks[cap] = cpu.copy()
    return masks


class ElasticSolver:
    """Width step of the nested elastic build. Residence tiers are fixed: 0 = GPU at 67 (and above),
    1 = GPU only from the 76 placement, 2 = CPU at every cap. One (u, d) per expert for every cap.
        min  sum obj[e, p_e] + mu * (lat_67 + lat_76)
        s.t. tier-0 MiB on rank r <= 67 GiB, tier-0/1 MiB on rank r <= 76 GiB      prices lam[0, r], lam[1, r]
             <= K distinct pairs among tier-0/1 experts per layer (exact enumeration); tier 2 free
             single-expert UCB caps and the tested envelope (options removed)"""

    def __init__(self, dmg: rd.Damage, rank, act, dec, k: int):
        self.dmg, self.rank = dmg, rank
        self.sets = rd.subsets(k)
        self.setmask = np.zeros((len(self.sets), len(PAIRS)), bool)
        for i, s in enumerate(self.sets):
            self.setmask[i, list(s)] = True
        self.lat_g = act[:, :, None] * MB_PAIR[None, None, :] * (2**20 / GPU_BW)
        self.lat_c = np.maximum(act[:, :, None] * MB_PAIR[None, None, :] * (2**20 / (2 * SOCK_BW)), dec[:, :, None])
        self.bad = np.where(dmg.allowed, 0.0, np.inf)
        self.set_objective(dmg.objective())

    def set_objective(self, obj) -> None:
        self.obj = obj + self.bad

    def cost(self, l, tier, lam, mu):
        t = tier[l]
        g0, g1 = (t == 0)[:, None], (t <= 1)[:, None]
        lat = np.where(g0, 2 * self.lat_g[l], np.where(g1, self.lat_c[l] + self.lat_g[l], 2 * self.lat_c[l]))
        price = (lam[0][self.rank[l]][:, None] * g0 + lam[1][self.rank[l]][:, None] * g1) * MB_PAIR[None, :]
        return self.obj[l] + mu * lat + price

    def solve(self, tier, lam, mu):
        pid = np.zeros((N_LAYERS, N_EXP), np.int64)
        chosen, value = [], 0.0
        for l in range(N_LAYERS):
            c = self.cost(l, tier, lam, mu)
            ins = tier[l] <= 1
            gm = np.where(self.setmask[:, None, :], c[None], np.inf)
            best_in = gm.min(2)
            tot = np.where(ins[None, :], best_in, c.min(1)[None, :]).sum(1)
            s = int(tot.argmin())
            pid[l] = np.where(ins, gm[s].argmin(1), c.argmin(1))
            chosen.append(self.sets[s])
            value += float(tot[s])
        self.last_value = value
        return pid, chosen

    def used(self, pid, tier) -> np.ndarray:
        mb = MB_PAIR[pid]
        return np.array([[mb[(self.rank == r) & (tier <= lvl)].sum() for r in range(4)] for lvl in (0, 1)])

    def fit(self, tier, lims, mu, lam0=None, rounds=2):
        lam = np.zeros((2, 4)) if lam0 is None else lam0.copy()

        def over(t, j, r):
            return bool(self.used(self.solve(tier, t, mu)[0], tier)[j, r] > lims[j])

        for _ in range(rounds):
            old = lam.copy()
            for j, r in itertools.product((1, 0), range(4)):
                t = lam.copy()
                t[j, r] = 0.0
                if not over(t, j, r):
                    lam[j, r] = 0.0
                    continue
                hi = max(lam[j, r] * 2.0, 1e-8)
                t[j, r] = hi
                while over(t, j, r):
                    hi *= 4.0
                    t[j, r] = hi
                lo = hi / 4.0
                for _ in range(8):
                    mid = float(np.sqrt(lo * hi))
                    t[j, r] = mid
                    if over(t, j, r):
                        lo = mid
                    else:
                        hi = mid
                    if hi / lo < 1.02:
                        break
                lam[j, r] = hi
            if np.allclose(lam, old, rtol=3e-2, atol=0.0):
                break
        pid, chosen = self.solve(tier, lam, mu)
        for _ in range(300):                                   # repair cross-coordinate drift
            ov = self.used(pid, tier) > np.array(lims)[:, None] + 1e-6
            if not ov.any():
                break
            lam = np.where(ov, np.maximum(lam * 1.05, 1e-8), lam)
            pid, chosen = self.solve(tier, lam, mu)
        assert (self.used(pid, tier) <= np.array(lims)[:, None] + 1e-6).all()
        return self.fill(pid, chosen, tier, lims, mu), chosen, lam

    def fill(self, pid, chosen, tier, lims, mu):
        """Spend leftover room (both cap levels) on the best cost reduction per MiB inside the pair sets."""
        pid = pid.copy()
        room = np.array(lims)[:, None] - self.used(pid, tier)
        zero = np.zeros((2, 4))
        cand = []
        for l in range(N_LAYERS):
            c = self.cost(l, tier, zero, mu)
            for e in np.flatnonzero(tier[l] <= 1):
                cur = c[e, pid[l, e]]
                for p in chosen[l]:
                    dmb = MB_PAIR[p] - MB_PAIR[pid[l, e]]
                    if dmb > 0 and c[e, p] < cur - 1e-15:
                        cand.append(((c[e, p] - cur) / dmb, l, e, p))
        cand.sort()
        done = set()
        for _, l, e, p in cand:
            if (l, e) in done:
                continue
            r = self.rank[l, e]
            dmb = MB_PAIR[p] - MB_PAIR[pid[l, e]]
            lv = [0, 1] if tier[l, e] == 0 else [1]
            if dmb <= 0 or any(room[j, r] < dmb for j in lv):
                continue
            pid[l, e] = p
            for j in lv:
                room[j, r] -= dmb
            done.add((l, e))
        return pid


def tiers_of(masks) -> np.ndarray:
    lo, hi = min(masks), max(masks)
    return np.where(~masks[lo], 0, np.where(~masks[hi], 1, 2))


def first_gpu(masks) -> np.ndarray:
    g = np.full((N_LAYERS, N_EXP), len(ELASTIC_CAPS), np.int64)
    for i, cap in reversed(list(enumerate(ELASTIC_CAPS))):
        g = np.where(~masks[cap], i, g)
    return g


def pinned_for(pid, chosen) -> np.ndarray:
    ok = np.zeros((N_LAYERS, len(PAIRS)), bool)
    for l, s in enumerate(chosen):
        ok[l, list(s)] = True
    return ~np.take_along_axis(ok, pid, 1)


class Elastic:
    def __init__(self, guard: bool):
        self.dmg = damage(guard)
        self.crank, self.act, self.dec, self.base = rd.baselines(list(ELASTIC_CAPS), save=False)
        self.lat_fit, self.lat_dev = rd.Latency("fit"), rd.Latency("dev")
        self.budget, self.cvar_ref = {}, None
        for cap in ELASTIC_CAPS:
            ru, rdd, cpu = self.base[cap]["control"]
            self.budget[cap] = self.lat_fit.run(ru, rdd, self.crank, cpu, rd.CASES_FIT)
        ru, rdd, _ = self.base[67]["control"]
        self.cvar_ref = self.dmg.cvar90(to_pid(ru, rdd), self.dmg.m["X_fit"])[0]  # strictest (67) control tail

    def place(self, pid, chosen, rank):
        u, d = to_ud(pid)
        return nested_place(rank, 4.0 * (u + d) + META_MIB, self.act, self.dec, ELASTIC_CAPS, pinned_for(pid, chosen))

    def latency(self, pid, rank, masks, which="fit", caps=(67, 76)):
        u, d = to_ud(pid)
        L = self.lat_fit if which == "fit" else self.lat_dev
        cases = rd.CASES_FIT if which == "fit" else rd.CASES_DEV
        return {cap: L.run(u, d, rank, masks[cap], cases) for cap in caps}

    def ok(self, lat) -> bool:
        return all(lat[cap][cs][0] <= self.budget[cap][cs][0] * 1.0005 for cap in lat for cs in rd.CASES_FIT)

    def optimize(self, pid0, chosen0, rank, rounds=3, mu0=0.0, lam0=None, trace=None):
        """Alternate (a) width step with residence tiers fixed and (b) nested placement with experts
        whose pair is outside the layer's GPU menu pinned to the CPU. The latency price mu is set by
        bisection on the step latency of the full (a)+(b) result at 67 and 76 GiB. The start is the
        given widths with an UNPINNED placement (its tiers only seed round 0; it is not a candidate)."""
        sol = ElasticSolver(self.dmg, rank, self.act, self.dec, 3)
        base_obj = sol.obj.copy()
        score = lambda p: float(np.take_along_axis(base_obj, p[:, :, None], 2).sum())
        lims = (67 * 1024.0, 76 * 1024.0)
        trace = [] if trace is None else trace
        u0, d0 = to_ud(pid0)
        masks = nested_place(rank, 4.0 * (u0 + d0) + META_MIB, self.act, self.dec, ELASTIC_CAPS,
                             np.zeros((N_LAYERS, N_EXP), bool))
        best, mu, lam = None, mu0, lam0

        def step(tier, m_, l_):
            p, ch, la = sol.fit(tier, lims, m_, l_)
            ms = self.place(p, ch, rank)
            lt = self.latency(p, rank, ms)
            return dict(pid=p, chosen=ch, lam=la, masks=ms, lat=lt, ok=self.ok(lt), obj=score(p), mu=m_)

        def width_step(tier, mu_lo, lam):
            res = step(tier, mu_lo, lam)
            if res["ok"]:
                return res
            lo, hi, last = mu_lo, max(2.0 * mu_lo, 2e-6), res
            while True:
                res = step(tier, hi, last["lam"])
                if res["ok"]:
                    break
                lo, hi, last = hi, hi * 4.0, res
                if hi > 0.5:
                    return res
            for _ in range(5):
                mid = float(np.sqrt(lo * hi)) if lo > 0 else hi / 4.0
                r = step(tier, mid, res["lam"])
                if r["ok"]:
                    hi, res = mid, r
                else:
                    lo = mid
                if lo > 0 and hi / lo < 1.3:
                    break
            return res

        for it in range(rounds):
            res = width_step(tiers_of(masks), mu * 0.5 if mu else 0.0, lam)
            masks, mu, lam = res["masks"], res["mu"], res["lam"]
            lat = res["lat"]
            trace.append(dict(step=f"round{it}", ok=res["ok"], obj=res["obj"], mu=mu, n_gpu67=int((~masks[67]).sum()),
                              n_gpu76=int((~masks[76]).sum()),
                              lat={c: {k: round(v[0], 3) for k, v in x.items()} for c, x in lat.items()}))
            log(f"  elastic round {it}: ok={res['ok']} obj {res['obj']:.4f} mu {mu:.3g} lat67 "
                f"{ {k: round(v[0], 2) for k, v in lat[67].items()} } lat76 { {k: round(v[0], 2) for k, v in lat[76].items()} }")
            if res["ok"] and (best is None or res["obj"] < best["obj"]):
                best = res
        if best is None:
            raise RuntimeError("no elastic schedule met both latency budgets")
        # CVaR-90 tool tail: tilt toward the tail sessions if the strictest control's tail is exceeded.
        X = self.dmg.m["X_fit"]
        best["nu"] = 0.0
        best["cvar"], tail = self.dmg.cvar90(best["pid"], X)
        tails = set(tail.tolist())
        for nu in (0.5, 2.0, 8.0):
            if best["cvar"] <= self.cvar_ref:
                break
            sol.set_objective(self.dmg.objective(X[sorted(tails)].mean(0), nu))
            res = width_step(tiers_of(best["masks"]), best["mu"], best["lam"])
            res["obj"] = score(res["pid"])
            cv, tail = self.dmg.cvar90(res["pid"], X)
            tails |= set(tail.tolist())
            trace.append(dict(step=f"tilt{nu}", ok=res["ok"], cvar=cv, obj=res["obj"]))
            if res["ok"] and cv < best["cvar"]:
                best = dict(res, nu=nu, cvar=cv)
        sol.set_objective(self.dmg.objective())
        best["trace"] = trace
        return best


def coactivation(l: int, gpu_w: np.ndarray, ep) -> np.ndarray:
    """Fit-side co-routed pair counts (top-8 of the 5.5M-position route pass, ep4_replay's fit sample),
    restricted to pairs that are both GPU-resident, summed over the elastic cap levels."""
    x = ep.trace(l)[ep.ix].astype(np.int64)
    i, j = np.triu_indices(8, k=1)
    c = np.bincount((N_EXP * x[:, i] + x[:, j]).ravel(), minlength=N_EXP * N_EXP).reshape(N_EXP, N_EXP).astype(np.float64)
    c += c.T
    return c * gpu_w


def repartition(pid: np.ndarray, masks: dict, act: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fresh EP4 partition for the elastic hot sets.
    1. Per layer, deal experts group by group (group = first cap at which the expert is GPU-resident x
       width pair), balancing each group's count and the layer's activation-weighted GPU MiB per rank;
       64 experts per rank. 2. Permute the four rank labels per layer to balance cumulative GPU GiB per
       rank at every cap. 3. Co-activation anti-affinity swaps inside a group (exact byte invariance at
       every cap), keeping the layer's activation load within its starting spread or 2%."""
    import ep4_replay as ep
    g = first_gpu(masks)
    mb = MB_PAIR[pid]
    load = act * mb
    grp = g * len(PAIRS) + pid
    rank = np.zeros((N_LAYERS, N_EXP), np.int64)
    for l in range(N_LAYERS):
        cnt, gcnt, ld = np.zeros(4, int), {}, np.zeros(4)
        order = np.lexsort((-load[l], grp[l]))
        for e in order:
            k = int(grp[l, e])
            gc = gcnt.setdefault(k, np.zeros(4, int))
            free = np.flatnonzero(cnt < 64)
            if g[l, e] < len(ELASTIC_CAPS):
                r = free[np.lexsort((ld[free], gc[free]))[0]]
                ld[r] += load[l, e]
            else:
                r = free[np.argmin(cnt[free])]
            rank[l, e] = r
            cnt[r] += 1
            gc[r] += 1
    # 2. label permutation per layer, largest per-layer imbalance first
    lv = np.stack([~masks[c] for c in ELASTIC_CAPS])                 # (4 caps, 63, 256) GPU-resident
    per = np.stack([[[(mb[l] * lv[k, l])[rank[l] == r].sum() for r in range(4)] for k in range(4)]
                    for l in range(N_LAYERS)])                        # (63, caps, ranks)
    cum = np.zeros((4, 4))
    perms = list(itertools.permutations(range(4)))
    for l in np.argsort(-(per.max(2) - per.min(2)).max(1)):
        best = min(perms, key=lambda p: float((cum + per[l][:, list(p)]).max(1).sum()))
        inv = np.empty(4, int)
        inv[list(best)] = np.arange(4)                                # new label of old rank
        rank[l] = inv[rank[l]]
        cum += per[l][:, list(best)]
    # 3. anti-affinity swaps within groups
    stats = dict(swaps=0)
    for l in range(N_LAYERS):
        gw = sum(np.outer(lv[k, l], lv[k, l]) for k in range(4)).astype(np.float64)
        c = coactivation(l, gw, ep)
        r = rank[l].copy()
        pop = load[l] * lv[-1, l]
        loads = np.bincount(r, pop, minlength=4)
        tot = max(loads.sum(), 1e-12)
        limit = max(np.abs(loads / tot - 0.25).max() + 1e-9, 0.02)
        same = grp[l][:, None] == grp[l][None, :]
        for _ in range(200):
            cost = c @ np.eye(4)[r]
            move = cost[:, r] - cost[np.arange(N_EXP), r, None]
            delta = move + move.T - 2 * c
            rem = (loads[r, None] - pop[:, None] + pop[None, :]) / tot
            ok = np.abs(rem - 0.25) <= limit
            delta[(r[:, None] == r[None, :]) | ~same | ~ok | ~ok.T] = 0
            a, b = divmod(int(delta.argmin()), N_EXP)
            if delta[a, b] >= 0:
                break
            loads[r[a]], loads[r[b]] = rem[a, b] * tot, rem[b, a] * tot
            r[a], r[b] = r[b], r[a]
            stats["swaps"] += 1
        rank[l] = r
    assert all((np.bincount(rank[l], minlength=4) == 64).all() for l in range(N_LAYERS))
    return rank, stats


def rank_metrics(pid, rank, masks, act) -> dict:
    """Per-cap GPU GiB per rank, per-layer activation-load imbalance, dev co-location of co-routed pairs."""
    import ep4_replay as ep
    mb = MB_PAIR[pid]
    out = {}
    for cap in ELASTIC_CAPS:
        gpu = ~masks[cap]
        per = np.array([(mb * gpu)[rank == r].sum() for r in range(4)]) / 1024
        lay = np.array([[(act[l] * mb[l] * gpu[l])[rank[l] == r].sum() for r in range(4)] for l in range(N_LAYERS)])
        imb = float(np.mean(lay.max(1) / np.maximum(lay.mean(1), 1e-12)))
        out[cap] = dict(gpu_GiB_per_rank=[round(float(x), 3) for x in per], gpu_GiB_spread=round(float(per.max() - per.min()), 3),
                        layer_load_max_over_mean=round(imb, 4))
    i, j = np.triu_indices(8, k=1)
    for cap in (67, 76):
        gpu = ~masks[cap]
        same = tot = 0
        for l in range(N_LAYERS):
            x = ep.trace(l)[ep.dev][::4].astype(np.int64)
            a, b = x[:, i].ravel(), x[:, j].ravel()
            both = gpu[l, a] & gpu[l, b]
            tot += int(both.sum())
            same += int((both & (rank[l, a] == rank[l, b])).sum())
        out[cap]["dev_coroute_same_rank"] = round(same / max(tot, 1), 4)
    return out


def check_nested(pid, chosen, masks, rank) -> dict:
    caps = sorted(masks)
    nested = all(bool((masks[caps[i]] >= masks[caps[i + 1]]).all()) for i in range(len(caps) - 1))
    menu_ok, max_pairs, cap_ok, steps = True, 0, True, []
    mb = MB_PAIR[pid]
    allowed = np.zeros((N_LAYERS, len(PAIRS)), bool)
    for l, s in enumerate(chosen):
        allowed[l, list(s)] = True
    for cap in caps:
        gpu = ~masks[cap]
        for l in range(N_LAYERS):
            ps = set(pid[l, gpu[l]].tolist())
            max_pairs = max(max_pairs, len(ps))
            menu_ok &= all(allowed[l, p] for p in ps)
        per = np.array([(mb * gpu)[rank == r].sum() for r in range(4)]) / 1024
        cap_ok &= bool((per <= cap + 1e-9).all())
    for a, b in zip(caps[:-1], caps[1:]):
        prom = masks[a] & ~masks[b]
        steps.append(dict(from_cap=a, to_cap=b, promoted=int(prom.sum()), promoted_GiB=round(float(mb[prom].sum() / 1024), 3)))
    return dict(nested=nested, width_maps=1, cpu_gpu_width_mismatches=0, max_gpu_pairs_per_layer=int(max_pairs),
                gpu_pairs_within_manifest_menu=bool(menu_ok), per_rank_caps_met=cap_ok, promotions=steps)


def stage_elastic(guard_variants=(False, True)) -> None:
    MAPS.mkdir(parents=True, exist_ok=True)
    results = {}
    # How far the independent per-cap DP schedules are from an elastic build.
    z67 = np.load(rd.MAPS / "residence_dp_3pair_67.npz")
    z76 = np.load(rd.MAPS / "residence_dp_3pair_76.npz")
    p67, p76 = to_pid(z67["u"].astype(int), z67["d"].astype(int)), to_pid(z76["u"].astype(int), z76["d"].astype(int))
    results["independent_dp_67_vs_76"] = dict(
        width_differs=int((p67 != p76).sum()),
        gpu_at_67_but_cpu_at_76=int((~z67["cpu"] & z76["cpu"]).sum()),
        gpu_at_67_cpu_at_76_or_width_differs=int(((~z67["cpu"]) & (z76["cpu"] | (p67 != p76))).sum()))
    log(f"independent DP 67 vs 76: {results['independent_dp_67_vs_76']}")
    chosen0 = [tuple(int(x) for x in row if x >= 0) for row in z67["gpu_sets"]]
    for guard in guard_variants:
        tag = "guard" if guard else "base"
        t0 = time.time()
        E = Elastic(guard)
        log(f"elastic[{tag}]: budgets 67 { {k: round(v[0], 2) for k, v in E.budget[67].items()} } "
            f"76 { {k: round(v[0], 2) for k, v in E.budget[76].items()} } cvar ref {E.cvar_ref:.4f}")
        a = E.optimize(p67, chosen0, E.crank, rounds=3)
        rank_new, rstats = repartition(a["pid"], a["masks"], E.act)
        masks_rp = E.place(a["pid"], a["chosen"], rank_new)
        b = E.optimize(a["pid"], a["chosen"], rank_new, rounds=2, mu0=a["mu"], lam0=None)
        res = {}
        for name, (s, rank) in {"cap160_rank": (a, E.crank), "repartitioned_same_widths": (dict(a, masks=masks_rp), rank_new),
                                "repartitioned_reoptimized": (b, rank_new)}.items():
            pid, masks = s["pid"], s["masks"]
            lat_dev = E.latency(pid, rank, masks, "dev", ELASTIC_CAPS)
            idx = E.dmg.indices(pid)
            res[name] = dict(indices={k: round(v, 4) for k, v in idx.items()},
                             cvar_fit=round(E.dmg.cvar90(pid, E.dmg.m["X_fit"])[0], 4),
                             cvar_dev=round(E.dmg.cvar90(pid, E.dmg.m["X_dev"])[0], 4),
                             latency_ok_fit=bool(E.ok(E.latency(pid, rank, masks))),
                             dev_latency={c: {k: [round(v[0], 3), round(v[1], 3)] for k, v in x.items()} for c, x in lat_dev.items()},
                             rank_metrics=rank_metrics(pid, rank, masks, E.act),
                             checks=check_nested(pid, s["chosen"], masks, rank))
            u, d = to_ud(pid)
            np.savez_compressed(MAPS / f"elastic_{tag}_{name}.npz", u=u.astype(np.int8), d=d.astype(np.int8),
                                rank=rank.astype(np.int8), **{f"cpu_{c}": masks[c] for c in ELASTIC_CAPS},
                                gpu_sets=np.array([list(x) + [-1] * (3 - len(x)) for x in s["chosen"]], np.int8))
            log(f"elastic[{tag}] {name}: work {idx['fit_work']:.3f}/{idx['dev_work']:.3f} tool {idx['fit_tool']:.3f}/"
                f"{idx['dev_tool']:.3f} dev C1T9@67 {lat_dev[67]['C1T9'][0]:.2f} @76 {lat_dev[76]['C1T9'][0]:.2f} "
                f"C8T9@67 {lat_dev[67]['C8T9'][0]:.2f} @76 {lat_dev[76]['C8T9'][0]:.2f}")
        # controls at the same caps (dev latency) for comparison
        ctrl = {}
        for cap in ELASTIC_CAPS:
            ru, rdd, cpu = E.base[cap]["control"]
            ctrl[cap] = dict(indices={k: round(v, 4) for k, v in E.dmg.indices(to_pid(ru, rdd)).items()},
                             dev_latency={k: [round(v[0], 3), round(v[1], 3)] for k, v in
                                          E.lat_dev.run(ru, rdd, E.crank, cpu, rd.CASES_DEV).items()})
        jdump(OUT / f"elastic_{tag}.json", dict(results, variants=res, controls=ctrl, repartition=rstats,
                                                 trace_a=a["trace"], trace_b=b["trace"], seconds=round(time.time() - t0)))
        log(f"elastic[{tag}] done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------- audit
def schedules() -> dict[str, dict]:
    out = {}
    for cap in (67, 76):
        z = np.load(rd.MAPS / f"residence_dp_3pair_{cap}.npz")
        out[f"pandora_dp_3pair_{cap}"] = dict(u=z["u"].astype(int), d=z["d"].astype(int), cpu=z["cpu"])
    for f in sorted(MAPS.glob("elastic_*_repartitioned_reoptimized.npz")):
        z = np.load(f)
        name = f.stem.replace("_repartitioned_reoptimized", "")
        for cap in (67, 76):
            out[f"{name}_{cap}"] = dict(u=z["u"].astype(int), d=z["d"].astype(int), cpu=z[f"cpu_{cap}"])
    for key in ("2.90", "3.08"):
        z = np.load(rd.MAPS / f"vram_residence_dp_3pair_speedmatch_{key}.npz")
        out[f"vram_3pair_sm_{key}"] = dict(u=z["u"].astype(int), d=z["d"].astype(int), cpu=None)
        g = MAPS / f"vram_3pair_sm_guard_{key}.npz"
        if g.exists():
            z = np.load(g)
            out[f"vram_3pair_sm_guard_{key}"] = dict(u=z["u"].astype(int), d=z["d"].astype(int), cpu=None)
    z = np.load(ROOT / "runs/elastic-290/cap160.npz")
    out["ref_cap160"] = dict(u=z["u"].astype(int), d=z["d"].astype(int), cpu=None)
    u, d = rd.hbp_v2_widths()
    out["ref_hbp_v2"] = dict(u=u, d=d, cpu=None)
    return out


def stage_audit() -> None:
    nu, nd, npid = native_pairs()
    natb = (nu + nd)[:, None]
    dmg = rd.Damage(False, TRUST_RHO)
    m = dmg.m
    mix = rd.ALPHA_WORK * m["x_work"] + rd.ALPHA_TOOL * m["x_tool"]
    rm = list(csv.DictReader((OUT / "router_margins.csv").open(encoding="utf-8")))
    thin = np.array([float(r[f"all_frac_below_{THIN}"]) for r in rm])
    tool_thin = np.array([float(r[f"tool_frac_below_{THIN}"]) for r in rm])
    thin_set = np.argsort(-thin)[:N_THIN_LAYERS]
    natpid = np.repeat(npid[:, None], N_EXP, 1)
    nat_dm = np.take_along_axis(dmg.dm["work"], natpid[:, :, None], 2)[:, :, 0]
    fm = np.load(OUT / "flip_model.npz")
    qs, sigma = fm["quantiles"], fm["sigma"]
    sens = np.array([float(r["flip_sensitivity_pp_per_10pct_sigma"]) for r in rm])
    vul10 = np.argsort(-sens)[:N_THIN_LAYERS]
    # MoE output error power per layer (dev routing, model mean error), and what native 3.25 puts upstream
    power = lambda pid: (m["xd_work"] * np.take_along_axis(dmg.err, pid[:, :, None], 2)[:, :, 0]).sum(1)
    nat_up = np.concatenate([[0.0], np.cumsum(power(natpid))[:-1]])
    pred_nat = np.array([flip_rate(qs[l], sigma[l]) for l in range(N_LAYERS)])
    rows, per_layer = [], []
    for name, s in schedules().items():
        pid = to_pid(s["u"], s["d"])
        up = np.concatenate([[0.0], np.cumsum(power(pid))[:-1]])
        ratio = np.where(nat_up > 0, up / np.maximum(nat_up, 1e-30), 1.0)
        pred = np.array([flip_rate(qs[l], sigma[l] * np.sqrt(ratio[l])) for l in range(N_LAYERS)])
        dpp = 100 * (pred - pred_nat)
        below = (s["u"] + s["d"]) < natb
        inc = (np.take_along_axis(dmg.dm["work"], pid[:, :, None], 2)[:, :, 0] - nat_dm) / dmg.native_sum["work"]
        lay_mix = (mix * below).sum(1)
        lay_inc = inc.sum(1)
        pos = np.clip(lay_inc, 0, None)
        upstream = np.array([pos[:l].sum() for l in range(N_LAYERS)])          # perturbation entering layer l
        rows.append(dict(
            schedule=name, below_native=int(below.sum()),
            pred_top8_mismatch_pct_mean=round(float(100 * pred.mean()), 3),
            pred_delta_pp_vs_native_mean=round(float(dpp.mean()), 3),
            pred_delta_pp_vulnerable10=round(float(dpp[vul10].mean()), 3),
            pred_delta_pp_max=round(float(dpp.max()), 3), pred_delta_worst_layer=int(dpp.argmax() + 1),
            upstream_error_power_ratio_L63=round(float(ratio[-1]), 3),
            thin10_share_of_demoted_mix=round(float(lay_mix[thin_set].sum() / max(lay_mix.sum(), 1e-12)), 3),
            thin10_share_of_layers=round(N_THIN_LAYERS / N_LAYERS, 3),
            thin10_share_of_work_increment=round(float(pos[thin_set].sum() / max(pos.sum(), 1e-12)), 3),
            spearman_thin_vs_demoted_mix=round(float(np.corrcoef(rank_desc(thin[None])[0], rank_desc(lay_mix[None])[0])[0, 1]), 3),
            flip_exposure_index=round(float((thin * upstream).sum() / max(thin.sum() * pos.sum(), 1e-12)), 3),
            early_L1_15_share_of_work_increment=round(float(pos[:15].sum() / max(pos.sum(), 1e-12)), 3)))
        for l in sorted(set(thin_set.tolist()) | set(vul10.tolist())):
            per_layer.append(dict(schedule=name, layer=int(l + 1), thin_frac=round(float(thin[l]), 4),
                                  in_thin10=bool(l in thin_set), in_vulnerable10=bool(l in vul10),
                                  flip_sensitivity=round(float(sens[l]), 3), pred_delta_pp=round(float(dpp[l]), 3),
                                  tool_thin_frac=round(float(tool_thin[l]), 4), below_native=int(below[l].sum()),
                                  demoted_mix_share=round(float(lay_mix[l]), 4), work_increment=round(float(lay_inc[l]), 5),
                                  gpu_22=int((below[l] & (s["u"][l] == 2) & (s["d"][l] == 2) &
                                              (~s["cpu"][l] if s["cpu"] is not None else True)).sum())))
    write_csv(OUT / "thin_margin_audit.csv", rows)
    write_csv(OUT / "thin_margin_layers.csv", per_layer)

    # Cold-hot classification
    target = coldhot_sets()
    flo = np.load(OUT / "agentic_floor.npz")
    ch_rows, summ = [], {}
    sch = schedules()
    for s_name in ("work", "tool"):
        ls, es = np.nonzero(target[s_name])
        for l, e in zip(ls, es):
            r = dict(slice=s_name, layer=int(l + 1), expert=int(e), native=pstr(npid[l]),
                     fit_rank=int(rank_desc(m[f"x_{s_name}"])[l, e]), dev_rank=int(rank_desc(m[f"xd_{s_name}"])[l, e]),
                     agentic_floor_rank=int(rank_desc(flo["work"])[l, e]))
            for name, s in sch.items():
                if name.startswith("ref_"):
                    continue
                p = PID[(int(s["u"][l, e]), int(s["d"][l, e]))]
                rel = "below" if PU[p] + PD[p] < natb[l, 0] else ("above" if PU[p] + PD[p] > natb[l, 0] else "native")
                res = "" if s["cpu"] is None else ("cpu" if s["cpu"][l, e] else "gpu")
                r[name] = f"{pstr(p)}{'/' + res if res else ''} {rel}"
            ch_rows.append(r)
    for name, s in sch.items():
        if name.startswith("ref_"):
            continue
        for s_name in ("work", "tool"):
            t = target[s_name]
            below = ((s["u"] + s["d"]) < natb) & t
            ent = dict(n=int(t.sum()), below_native=int(below.sum()))
            if s["cpu"] is not None:
                ent.update(cpu=int((s["cpu"] & t).sum()), gpu=int((~s["cpu"] & t).sum()),
                           gpu_below_native=int((~s["cpu"] & below).sum()), cpu_below_native=int((s["cpu"] & below).sum()))
            pid = to_pid(s["u"], s["d"])
            dd = (np.take_along_axis(dmg.dd[s_name], pid[:, :, None], 2)[:, :, 0] -
                  np.take_along_axis(dmg.dd[s_name], natpid[:, :, None], 2)[:, :, 0])
            ent["dev_increment_from_these"] = round(float((dd * t).sum() / dmg.native_sum_dev[s_name]), 4)
            ent["dev_increment_total"] = round(float(dd.sum() / dmg.native_sum_dev[s_name]), 4)
            summ.setdefault(name, {})[s_name] = ent
    write_csv(OUT / "coldhot_experts.csv", ch_rows)
    jdump(OUT / "coldhot_summary.json", summ)
    log("audit written")


# --------------------------------------------------------------------------------------- manifests
def nonrouted_inventory() -> dict:
    """Exact non-routed tensor inventory from the BF16 checkpoint headers."""
    quant = {"attention": 0, "dense_layer0": 0, "shared_experts": 0, "output_head": 0}
    keep = {"tok_embeddings_f32": 0, "router_gate_kernel_bf16": 0, "router_bias_f32": 0,
            "expert_output_norm_scale_f32": 0, "norms_and_residual_scales_f32": 0}
    routed = 0
    for f in sorted(HEADERS.glob("*.json")):
        h = json.loads(f.read_text())["header"]
        for k, v in h.items():
            if k == "__metadata__":
                continue
            n = int(np.prod(v["shape"]))
            nbytes = v["data_offsets"][1] - v["data_offsets"][0]
            if k.endswith(("up_proj", "down_proj")) and "shared" not in k:
                routed += n
            elif "attention.wqkv" in k or "attention.wo" in k:
                quant["attention"] += n
            elif k.endswith(("feed_forward.up.weight", "feed_forward.down.weight")):
                quant["dense_layer0"] += n
            elif "shared_up_proj" in k or "shared_down_proj" in k:
                quant["shared_experts"] += n
            elif k == "output.weight":
                quant["output_head"] += n
            elif k == "tok_embeddings.weight":
                keep["tok_embeddings_f32"] += nbytes
            elif k.endswith("gate_kernel"):
                keep["router_gate_kernel_bf16"] += nbytes
            elif k.endswith("router_bias"):
                keep["router_bias_f32"] += nbytes
            elif k.endswith("feed_forward.expert_output_norm.scale"):
                keep["expert_output_norm_scale_f32"] += nbytes
            else:
                keep["norms_and_residual_scales_f32"] += nbytes
    assert routed == N_LAYERS * N_EXP * 2 * 8192 * 4096
    return dict(quantized_params=quant, quantized_bits=FIXED_BITS, kept_bytes=keep, routed_params=routed)


def totals(u, d, inv) -> dict:
    units = int((u + d).sum())
    q_params = sum(inv["quantized_params"].values())
    q_bytes = q_params * FIXED_BITS / 8
    routed_trellis = units * 4 * 2**20
    routed_meta = N_LAYERS * N_EXP * META_MIB * 2**20
    kept = sum(inv["kept_bytes"].values())
    denom = q_params + inv["routed_params"]
    return dict(
        routed_trellis_GiB=round(routed_trellis / 2**30, 4), routed_bpw=round(units / (2 * N_LAYERS * N_EXP), 5),
        routed_metadata_GiB_planning=round(routed_meta / 2**30, 4),
        routed_metadata_note="80 KiB per expert, the planning convention behind every GPU cap here",
        nonrouted_6bit_trellis_GiB=round(q_bytes / 2**30, 4), kept_unquantized_GiB=round(kept / 2**30, 4),
        model_total_GiB=round((routed_trellis + routed_meta + q_bytes + kept) / 2**30, 4),
        nominal_bpw_matrices=round((units * 8192 * 4096 + q_params * FIXED_BITS) / denom, 5),
        nominal_bpw_basis=("bits of every attention, dense, shared, routed and output matrix over their parameter count "
                           "(HawkBearPig v2's basis); excludes embedding, router, norms/scales, EXL3 metadata"))


def layer_entries(u, d, menus, rank=None, masks=None) -> list[dict]:
    nu, nd, _ = native_pairs()
    out = []
    for l in range(N_LAYERS):
        ent = dict(layer=l + 1, native_3_25=f"{nu[l]}/{nd[l]}", gpu_pair_menu=[pstr(p) for p in sorted(menus[l])],
                   up_bits=[int(x) for x in u[l]], down_bits=[int(x) for x in d[l]])
        if rank is not None:
            ent["rank"] = [int(x) for x in rank[l]]
        if masks is not None:
            for cap in ELASTIC_CAPS:
                ent[f"cpu_{cap}"] = [int(x) for x in masks[cap][l]]
        out.append(ent)
    return out


def mdump(path: Path, obj) -> None:
    """JSON with numeric arrays kept on one line (manifests carry ~110k per-expert integers)."""
    import re
    text = json.dumps(obj, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    text = re.sub(r"\[\s*([-0-9.eE,\s]+?)\s*\]", lambda m: "[" + ",".join(t.strip() for t in m.group(1).split(",")) + "]", text)
    path.write_text(text + "\n", encoding="utf-8")


def stage_manifests(pandora_variant: str, pandora_rank: str, vram_variant: str) -> None:
    MAN.mkdir(parents=True, exist_ok=True)
    inv = nonrouted_inventory()
    el = json.loads((OUT / f"elastic_{pandora_variant}.json").read_text())
    common = dict(
        schema="ergo-exl3-build-manifest/1", created="2026-12-14", generator="tools/claude_production_prep.py",
        source_model=dict(repo="Amazon-FMR/Ergo-bf16", revision="173c7520f36aca27fd694aeb5835c42b1a182827"),
        format=dict(quant_method="exl3", routed_unit="bits per weight per projection (up 8192x4096, down 4096x8192)",
                    fixed_tensors={"attention.wqkv / attention.wo (64 layers)": FIXED_BITS,
                                   "dense FFN, layer 0 (up / down)": FIXED_BITS,
                                   "shared experts (63 layers, up / down)": FIXED_BITS,
                                   "output.weight (head)": FIXED_BITS,
                                   "tok_embeddings": "f32, unquantized", "router gate_kernel": "bf16, unquantized",
                                   "router_bias, norms, residual and expert-output scales": "f32, unquantized"}),
        nonrouted_inventory=inv,
        exposure_mix=dict(name=rd.MIX, group_weights=rd.MIXES[rd.MIX] or "1/38 per domain",
                          groups={g: list(v) for g, v in rd.DOMAIN_GROUPS.items()}),
        indices_note=("predicted relative routed-expert output error vs native 3.25 (= 1.000), proxy objective from "
                      "tools/claude_residence_dp.py (Hawk depth weights x gate^2 exposure x fitted error model); "
                      f"fit = fit corpus under the '{rd.MIX}' domain mixture, fit_equal_mix = the same under 1/38 per "
                      "domain, dev = 38-session dev panel; not teacher KL"))
    deq = rd.Damage(False, TRUST_RHO, model=rd.model_path("equal"))
    eq_idx = lambda pid: {k: round(v, 4) for k, v in deq.indices(pid).items() if k.startswith("fit_")}

    # Hybrid EP4+CPU nested elastic
    z = np.load(MAPS / f"elastic_{pandora_variant}_{pandora_rank}.npz")
    u, d, rank = z["u"].astype(int), z["d"].astype(int), z["rank"].astype(int)
    masks = {c: z[f"cpu_{c}"] for c in ELASTIC_CAPS}
    menus = [[int(x) for x in row if x >= 0] for row in z["gpu_sets"]]
    v = el["variants"][pandora_rank]
    mb = 4.0 * (u + d) + META_MIB
    caps = {}
    for c in ELASTIC_CAPS:
        gpu = ~masks[c]
        per = [round(float((mb * gpu)[rank == r].sum() / 1024), 4) for r in range(4)]
        cpu_gib = float((mb * masks[c]).sum() / 1024)
        caps[str(c)] = dict(gpu_routed_GiB_per_rank=per, n_gpu=int(gpu.sum()), n_cpu=int(masks[c].sum()),
                            host_routed_GiB=round(cpu_gib, 4), host_routed_GiB_mirrored_2_sockets=round(2 * cpu_gib, 4),
                            dev_latency_ms_mean_p95=v["dev_latency"][str(c)])
    man = dict(common, name="pandora_residence_3pair_67_to_76",
               description=("Nested elastic 4x96 GiB EP4+CPU build: one width map for every cap; GPU-resident sets nested "
                            "67 c 68 c 72 c 76 GiB/GPU (EP4, routed bytes per rank incl. 80 KiB/expert metadata); "
                            "<= 3 distinct (up, down) pairs among GPU-resident experts per layer at every cap; "
                            "CPU-resident experts mirrored on both EPYC sockets."),
               guard="agentic deployment-mix exposure floor" if pandora_variant == "guard" else "none",
               ep_rank_map=pandora_rank, ep_ranks=4, caps_GiB_per_gpu=list(ELASTIC_CAPS), totals=totals(u, d, inv),
               per_cap=caps,
               predicted=dict(indices=v["indices"], indices_fit_equal_mix=eq_idx(to_pid(u, d)),
                              tool_cvar90_fit=v["cvar_fit"], tool_cvar90_dev=v["cvar_dev"]),
               checks=v["checks"], rank_metrics=v["rank_metrics"],
               layers=layer_entries(u, d, menus, rank, masks))
    mdump(MAN / "pandora_residence_3pair_67_to_76.json", man)

    vl = {r["name"]: r for r in json.loads((OUT / "vram_log.json").read_text())}
    dmg = rd.Damage(False, TRUST_RHO)
    per_tok = 8.0 * rd.routed_dispatch()
    jobs = [(key, base + ("" if var == vram_variant else ("_agentic_guard" if var == "guard" else "_broad_mix")), var)
            for key, base in (("2.90", "pure_vram_3pair_290_sm"), ("3.08", "pure_vram_3pair_308_sm"))
            for var in ("base", "guard")]
    for key, fname, variant in jobs:
        name = f"vram_3pair_sm{'_guard' if variant == 'guard' else ''}_{key}"
        z = np.load(MAPS / f"{name}.npz")
        u, d = z["u"].astype(int), z["d"].astype(int)
        menus = [[int(x) for x in row if x >= 0] for row in z["gpu_sets"]]
        pid = to_pid(u, d)
        gp = max(len(set(pid[l].tolist())) for l in range(N_LAYERS))
        assert gp <= 3 and all(set(pid[l].tolist()) <= set(menus[l]) for l in range(N_LAYERS))
        idx = dmg.indices(pid)
        man = dict(common, name=fname,
                   description=(f"Pure-VRAM (zero-offload) build, {key} bpw size class: every expert GPU-resident; "
                                "<= 3 distinct (up, down) pairs per layer; routed MiB read per token held at or below "
                                f"the size class's reference ({vl[name]['ref']:.1f} MiB/token incl. metadata). "
                                "Rank placement is deployment-specific and not included."),
                   guard="agentic deployment-mix exposure floor" if variant == "guard" else "none",
                   budget_class_bpw=key, totals=totals(u, d, inv),
                   routed_MiB_per_token=round(float((per_tok * MB_PAIR[pid]).sum()), 1),
                   predicted=dict(indices={k: round(x, 4) for k, x in idx.items()}, indices_fit_equal_mix=eq_idx(pid),
                                  tool_cvar90_fit=round(dmg.cvar90(pid, dmg.m["X_fit"])[0], 4),
                                  tool_cvar90_dev=round(dmg.cvar90(pid, dmg.m["X_dev"])[0], 4)),
                   checks=dict(max_pairs_per_layer=int(gp), pairs_within_menu=True,
                               L40e155=pstr(pid[39, 155]), L10e021=pstr(pid[9, 21])),
                   layers=layer_entries(u, d, menus))
        mdump(MAN / f"{fname}.json", man)
    sums = {f.name: sha(f) for f in sorted(MAN.glob("*.json"))}
    jdump(MAN / "SHA256SUMS.json", sums)
    log(f"manifests written: {list(sums)}")


def verify_manifest(path: Path) -> dict:
    """Re-derive every structural claim from the manifest JSON alone (no internal maps)."""
    m = json.loads(path.read_text(encoding="utf-8"))
    L = m["layers"]
    assert len(L) == N_LAYERS and all(len(x["up_bits"]) == N_EXP == len(x["down_bits"]) for x in L)
    u = np.array([x["up_bits"] for x in L])
    d = np.array([x["down_bits"] for x in L])
    assert set(np.unique(u)) <= {2, 3, 4} and set(np.unique(d)) <= {2, 3, 4}
    units = int((u + d).sum())
    out = dict(file=path.name, routed_trellis_GiB=units / 256, matches_totals=abs(units / 256 - m["totals"]["routed_trellis_GiB"]) < 1e-3)
    mb = 4.0 * (u + d) + META_MIB
    if "rank" in L[0]:
        rank = np.array([x["rank"] for x in L])
        assert all((np.bincount(rank[l], minlength=4) == 64).all() for l in range(N_LAYERS))
        masks = {c: np.array([x[f"cpu_{c}"] for x in L], bool) for c in ELASTIC_CAPS}
        out["nested"] = all(bool((masks[a] >= masks[b]).all()) for a, b in zip(ELASTIC_CAPS[:-1], ELASTIC_CAPS[1:]))
        worst, pairs_ok, maxp = {}, True, 0
        for c in ELASTIC_CAPS:
            gpu = ~masks[c]
            worst[c] = round(float(max((mb * gpu)[rank == r].sum() for r in range(4)) / 1024), 4)
            for l, x in enumerate(L):
                ps = {f"{a}/{b}" for a, b in zip(u[l][gpu[l]], d[l][gpu[l]])}
                maxp = max(maxp, len(ps))
                pairs_ok &= ps <= set(x["gpu_pair_menu"])
        out.update(max_rank_GiB=worst, caps_met=all(worst[c] <= c for c in ELASTIC_CAPS),
                   max_gpu_pairs_per_layer=maxp, gpu_pairs_in_menu=bool(pairs_ok))
    else:
        maxp = max(len({(a, b) for a, b in zip(u[l], d[l])}) for l in range(N_LAYERS))
        ok = all({f"{a}/{b}" for a, b in zip(u[l], d[l])} <= set(x["gpu_pair_menu"]) for l, x in enumerate(L))
        out.update(max_pairs_per_layer=maxp, pairs_in_menu=bool(ok))
    return out


def stage_compare() -> None:
    """Score this run's manifests next to the equal-mix ones under BOTH mixes and dev, one table."""
    dmg = {mix: rd.Damage(False, TRUST_RHO, model=rd.model_path(mix)) for mix in rd.MIXES}
    old = ROOT / "runs/claude-prod-prep/manifests"
    rows = []
    for folder, tag in ((old, "equal-mix build"), (MAN, f"{rd.MIX}-mix build")):
        if folder == old and MAN == old:
            continue
        for f in sorted(folder.glob("*.json")):
            if f.name == "SHA256SUMS.json":
                continue
            m = json.loads(f.read_text(encoding="utf-8"))
            u = np.array([x["up_bits"] for x in m["layers"]])
            d = np.array([x["down_bits"] for x in m["layers"]])
            pid = to_pid(u, d)
            r = dict(build=tag, manifest=f.stem, routed_GiB=round(float((u + d).sum() / 256), 3),
                     nominal_bpw=m["totals"]["nominal_bpw_matrices"])
            for mix, dm in dmg.items():
                i = dm.indices(pid)
                r[f"work_{mix}"], r[f"tool_{mix}"] = round(i["fit_work"], 4), round(i["fit_tool"], 4)
            i = dmg["equal"].indices(pid)
            r.update(work_dev=round(i["dev_work"], 4), tool_dev=round(i["dev_tool"], 4),
                     tool_cvar90_fit=round(dmg["equal"].cvar90(pid, dmg["equal"].m["X_fit"])[0], 4),
                     tool_cvar90_dev=round(dmg["equal"].cvar90(pid, dmg["equal"].m["X_dev"])[0], 4))
            if "per_cap" in m:
                for c in ("67", "76"):
                    lat = m["per_cap"][c]["dev_latency_ms_mean_p95"]
                    r[f"C1T9_{c}"], r[f"C8T9_{c}"] = lat["C1T9"][0], lat["C8T9"][0]
            else:
                r["MiB_per_token"] = m["routed_MiB_per_token"]
            rows.append(r)
    write_csv(OUT / "compare_manifests.csv", rows)
    for r in rows:
        log(f"compare {r}")


def stage_verify() -> None:
    sums = json.loads((MAN / "SHA256SUMS.json").read_text())
    res = []
    for f in sorted(MAN.glob("*.json")):
        if f.name == "SHA256SUMS.json":
            continue
        r = verify_manifest(f)
        r["sha256_ok"] = sums.get(f.name) == sha(f)
        res.append(r)
        log(f"verify {r}")
    jdump(OUT / "manifest_verification.json", res)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["router", "guard", "vram", "elastic", "audit", "manifests", "verify", "compare",
                                      "all"])
    ap.add_argument("--mix", default="equal", choices=list(rd.MIXES),
                    help="work-exposure domain mixture (see claude_residence_dp.py); 'community' reads "
                         "runs/claude-residence-dp-community and writes runs/claude-prod-prep-community")
    ap.add_argument("--elastic-variants", nargs="+", default=["base", "guard"], choices=["base", "guard"])
    ap.add_argument("--pandora", default="guard", choices=["base", "guard"], help="elastic variant for the manifest")
    ap.add_argument("--pandora-rank", default="repartitioned_reoptimized",
                    choices=["cap160_rank", "repartitioned_reoptimized"], help="EP4 rank map for the manifest")
    ap.add_argument("--vram", default="base", choices=["base", "guard"],
                    help="pure-VRAM variant written under the plain manifest names (the other gets a suffix)")
    a = ap.parse_args()
    set_mix(a.mix)
    OUT.mkdir(parents=True, exist_ok=True)
    stages = (["router", "guard", "vram", "elastic", "audit", "manifests", "verify", "compare"] if a.stage == "all"
              else [a.stage])
    for s in stages:
        t = time.time()
        if s == "router":
            stage_router()
        elif s == "guard":
            stage_guard()
        elif s == "vram":
            stage_vram()
        elif s == "elastic":
            stage_elastic(tuple(v == "guard" for v in a.elastic_variants))
        elif s == "audit":
            stage_audit()
        elif s == "manifests":
            stage_manifests(a.pandora, a.pandora_rank, a.vram)
        elif s == "verify":
            stage_verify()
        elif s == "compare":
            stage_compare()
        log(f"stage {s} done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
