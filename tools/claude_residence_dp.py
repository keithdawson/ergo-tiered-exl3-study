"""Residence-aware unified (up, down, residence) optimizer for Ergo routed experts on 4x96 GiB EP4+CPU.

CPU only: numpy, no torch, no GPU calls. Reads the fit corpus routes (runs/ergo-v2-5500k), the
public study measurements, Hawk's depth survey and the existing placement/latency tooling. Never
opens ergo_calib_corpus/v2/eval. Writes only to runs/claude-residence-dp/.

Stages (each caches its output; run in order, or `all`):
  cache     per-session gate^2 exposure (work vs tool) from the fit routes, dev tool spans,
            fixed latency batches (dev batches identical to runs/gemini-overnight/residence_sim.py)
  model     scale-calibrated 63-layer error table + per-expert measurements + bootstrap UCBs
  optimize  joint (u, d, residence) per GPU cap and pair menu (block-coordinate: exact per-layer
            width solve under per-rank byte prices <-> latency-aware nested placement), inside a
            depth-aware tested envelope, latency budget = the CPU-restored control's, then a
            CVaR-90 tool-tail tilt; also writes the baseline schedules
            (--robust: dev exposure for every expert; --no-trust: drop the envelope, reference only)
  vram      pure-VRAM / zero-offload builds (`optimize --no-offload` is the same): every expert on GPU,
            one total routed budget (2.75 / 2.90 / 3.08 bpw = 346.5 / 365.375 / 385 GiB), same error
            table, UCBs, single-expert caps and CVaR-90 guard (reference: EP4 2.75, cap160,
            HawkBearPig v2); envelope = depth bands + the size class's reference demotions; each menu
            twice: bytes only, and `_speedmatch` (routed MiB/token <= the reference's); reports the
            Lagrangian duality gap
  frontier  quality vs latency at 67 and 76 GiB (3-pair, envelope on)
  evaluate  memory, predicted work/tool error, tool CVaR-90, 63-layer mirrored_dyn step latency
  spotchecks / report   margin_spotchecks.json, comparison.csv, comparison.md

    .\\venvs\\ergo-route\\Scripts\\python.exe tools\\claude_residence_dp.py all
    .\\venvs\\ergo-route\\Scripts\\python.exe tools\\claude_residence_dp.py optimize --robust --menus 3
    .\\venvs\\ergo-route\\Scripts\\python.exe tools\\claude_residence_dp.py optimize --no-trust --menus 3
    .\\venvs\\ergo-route\\Scripts\\python.exe tools\\claude_residence_dp.py frontier
    .\\venvs\\ergo-route\\Scripts\\python.exe tools\\claude_residence_dp.py optimize --no-offload
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/claude-residence-dp"
CACHE = OUT / "cache"
MAPS = OUT / "maps"
STUDY = ROOT / "ergo-tiered-exl3-study/data"
FIT_DATA = ROOT / "ergo_calib_corpus/v2/fit/data"
ROUTES = ROOT / "runs/ergo-v2-5500k/routes"
assert "eval" not in FIT_DATA.parts, "never read the sealed eval split"

N_LAYERS, N_EXP = 63, 256
PAIRS = [(u, d) for u in (2, 3, 4) for d in (2, 3, 4)]
PID = {p: i for i, p in enumerate(PAIRS)}
PU = np.array([u for u, _ in PAIRS])
PD = np.array([d for _, d in PAIRS])
META_MIB = 80.0 / 1024.0
MB_PAIR = 4.0 * (PU + PD) + META_MIB          # MiB per expert, incl. 80 KiB metadata (same as placement code)
CAPS = [67, 68, 72, 76]
GPU_BW = 1.5e6                                 # bytes per microsecond per GPU (1.5 TB/s), as in residence_sim
SOCK_BW = 4.5e5                                # bytes per microsecond per socket (450 GB/s)
DISP_US = 25.0                                 # fixed CPU dispatch floor per layer when the CPU is active
Z_UCB = 1.645                                  # one-sided 95%
SIGMA_MEAS = 0.10                              # log-sd for a directly measured (expert, pair) relative error
SIGMA_MEAS_PAIR = 0.20                         # log-sd for an unmeasured pair of a measured expert
ALPHA_WORK, ALPHA_TOOL = 0.70, 0.30            # existing 70/30 work/tool mixture
TAU_SINGLE = 0.002                             # no single expert may add >0.2% of a slice's native total
MIN_TOOL_SESSION = 64                          # tool tokens needed for a session to enter the CVaR tail
# Trust region (tested envelope) per depth band: (first layer, last layer, max 70/30 fit gate^2 share
# below native width, max experts below native width).
#   L1-15  : Exp 3's deepest L10 arm (160/256, ~34% tool exposure) and cap160's own early regime;
#            Job 2 ran 128/layer down-only in five early layers with no KL cliff.
#   L16-31 : cap160's current regime (<=144/layer, ~22%); NOT tested end-to-end -- flagged.
#   L32-63 : Job 1's 96-expert L40 arm (10.7% fit exposure); the 128 arm (18%) was significantly
#            worse than uniform 3/3 at 2K-8K against the shipped reference.
TRUST_BANDS = ((1, 15, 0.35, 160), (16, 31, 0.22, 144), (32, 63, 0.10, 96))
TRUST_RHO = "bands"
CASES_DEV = ("C1T9", "C2T9", "C8T5", "C8T9")
CASES_FIT = ("C1T9", "C2T9", "C8T9")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n",
                    encoding="utf-8")


def native_pairs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rec = json.loads((STUDY / "hbp-reference/recipe-3.25bpw.json").read_text())
    nu = np.array(rec["up_bits"][1:], dtype=np.int32)
    nd = np.array(rec["down_bits"][1:], dtype=np.int32)
    return nu, nd, np.array([PID[(int(a), int(b))] for a, b in zip(nu, nd)])


# ----------------------------------------------------------------------------------------- cache
def stage_cache() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in (ROOT / "runs/ergo-v2-5500k/rows.jsonl").read_text().splitlines()]
    n_rows = len(rows)
    lengths = np.array([r["length"] for r in rows])
    offsets = np.array([r["offset"] for r in rows])
    pos_row = np.repeat(np.arange(n_rows, dtype=np.int32), lengths)
    sl = np.load(ROOT / "runs/night-design/slices.npz")
    train, dev, tool_train = sl["train"], sl["dev"], sl["tool"]
    labels = [str(x) for x in sl["labels"]]

    # Row metadata (domain, source group) from the fit corpus only; dev tool spans by re-tokenizing
    # the 38 panel rows exactly as tools/night_fit.py marked training tool spans (<ctrl3>..<ctrl4>).
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(next((ROOT / "models").glob("Ergo*/tokenizer.json"))))
    c3, c4 = tok.token_to_id("<ctrl3>"), tok.token_to_id("<ctrl4>")
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    group = np.full(n_rows, "", dtype=object)
    domain = np.array([r["domain"] for r in rows], dtype=object)
    dev_tool = np.zeros_like(dev)
    mismatch = 0
    for f in sorted(FIT_DATA.glob("*.jsonl")):
        for line in f.open(encoding="utf8"):
            r = json.loads(line)
            i = by_id.get(r["id"])
            if i is None:
                continue
            group[i] = r["split_group"]
            a = offsets[i]
            if dev[a] and "<ctrl3>" in r["text"]:
                ids = np.array(tok.encode(r["text"], add_special_tokens=False).ids)
                mismatch += int(len(ids) != lengths[i])
                for b, e in zip(np.flatnonzero(ids == c3), np.flatnonzero(ids == c4), strict=True):
                    lo, hi = a + min(b, lengths[i]), a + min(e + 1, lengths[i])
                    dev_tool[lo:hi] = True
    tool = tool_train | dev_tool
    role = np.where(train[offsets] >= 0, 0, np.where(dev[offsets], 1, 2))   # 0 fit, 1 dev, 2 excluded
    log(f"rows {n_rows}: fit {np.sum(role==0)}, dev {np.sum(role==1)}, excluded {np.sum(role==2)}; "
        f"tool tokens fit {int(tool_train.sum())}, dev {int(dev_tool.sum())} (dev length mismatches {mismatch})")

    g_work = np.zeros((n_rows, N_LAYERS, N_EXP), np.float32)
    g_tool = np.zeros_like(g_work)
    for l in range(N_LAYERS):
        ix = np.load(ROUTES / f"layer-{l + 1:02}.idx.npy", mmap_mode="r")
        w = np.load(ROUTES / f"layer-{l + 1:02}.w.npy", mmap_mode="r")
        for a in range(0, len(pos_row), 1_000_000):
            s = slice(a, a + 1_000_000)
            key = (pos_row[s].astype(np.int64)[:, None] * N_EXP + ix[s]).ravel()
            g2 = (w[s].astype(np.float64) ** 2).ravel()
            tm = np.repeat(tool[s], 8)
            g_work[:, l] += np.bincount(key[~tm], g2[~tm], minlength=n_rows * N_EXP).reshape(n_rows, N_EXP)
            g_tool[:, l] += np.bincount(key[tm], g2[tm], minlength=n_rows * N_EXP).reshape(n_rows, N_EXP)
        if l % 9 == 0:
            log(f"exposure layer {l + 1}")
    np.save(CACHE / "g_work.npy", g_work)
    np.save(CACHE / "g_tool.npy", g_tool)
    ntool = np.bincount(pos_row[tool], minlength=n_rows)
    np.savez_compressed(CACHE / "rows.npz", role=role, group=group.astype(str), domain=domain.astype(str),
                        length=lengths, offset=offsets, n_tool=ntool, labels=np.array(labels))

    # Latency batches. Dev batches reproduce residence_sim.py: ep4_replay's seeded tests, then one
    # C8T5 draw. Fit batches are separate draws over fit rows, used only inside the optimizer.
    sys.path.insert(0, str(ROOT / "tools"))
    import ep4_replay as ep
    dev_b = {k: ep.dev[ep.tests[k]] for k in ("C1T9", "C2T9", "C8T9")}
    dev_b["C8T5"] = ep.dev[ep.batches(8, 5)]
    rng = np.random.default_rng(91573)
    fit_rows = np.flatnonzero((role == 0) & (lengths >= 9))
    fit_b = {}
    for name, (c, t) in {"C1T9": (1, 9), "C2T9": (2, 9), "C8T9": (8, 9)}.items():
        pick = np.stack([rng.choice(fit_rows, c, replace=False) for _ in range(256)])
        start = offsets[pick] + (rng.random(pick.shape) * (lengths[pick] - t + 1)).astype(int)
        fit_b[name] = (start[:, :, None] + np.arange(t)).reshape(256, c * t)
        assert (train[fit_b[name]] >= 0).all()
    for tag, batches in (("dev", dev_b), ("fit", fit_b)):
        mult = {k: np.zeros((N_LAYERS, len(v), N_EXP), np.uint8) for k, v in batches.items()}
        for l in range(N_LAYERS):
            tr = np.load(ROUTES / f"layer-{l + 1:02}.idx.npy", mmap_mode="r")
            for k, pos in batches.items():
                ids = tr[pos.ravel()].reshape(len(pos), -1).astype(np.int64)
                key = (np.arange(len(pos))[:, None] * N_EXP + ids).ravel()
                mult[k][l] = np.bincount(key, minlength=len(pos) * N_EXP).reshape(len(pos), N_EXP)
        np.savez_compressed(CACHE / f"mult_{tag}.npz", **mult)
    import elastic_290 as el
    act, dec = el.train_cost()
    np.savez_compressed(CACHE / "train_cost.npz", act=act, dec=dec, decode_unit=el.decode_unit)
    log("cache done")


# ----------------------------------------------------------------------------------------- model
def _scores(path_glob: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((STUDY / path_glob).glob("*.json"))]


def measured_table(nu: np.ndarray, nd: np.ndarray) -> tuple[np.ndarray, dict]:
    """E[l, e, p] = relative gate-weighted error power (gated_sse / gated_ref) of fresh encodes."""
    E = np.full((N_LAYERS, N_EXP, len(PAIRS)), np.nan)
    src = {}
    for x in _scores("pilot-192/experts") + _scores("overnight-bf16-midlate/experts"):
        l, e = x["layer"] - 1, x["expert"]
        for key, s in x["scores"].items():
            if key.startswith("u") and len(key) == 4:
                p = (int(key[1]), int(key[3]))
            elif key in ("ship_up_d2", "ship_up_d3"):
                p = (int(nu[l]), int(key[-1]))    # shipped native up with a fresh down encode
                if not np.isnan(E[l, e, PID[p]]):
                    continue
            else:
                continue
            if p in PID and s["gated_ref"] > 0:
                E[l, e, PID[p]] = s["gated_sse"] / s["gated_ref"]
        src[(l, e)] = "pilot"
    union = json.loads((STUDY / "l10-l40-union/local_sse.json").read_text())["experts"]
    for x in union.values():
        l, e = x["layer"] - 1, x["expert"]
        nat = (int(x["native"][0]), int(x["native"][1]))
        for key, p in (("fresh_native", nat), ("u2d2", (2, 2))):
            s = x["scores"][key]
            if np.isnan(E[l, e, PID[p]]):
                E[l, e, PID[p]] = s["gated_sse"] / s["gated_ref"]
        src.setdefault((l, e), "union")
    return E, src


def fit_layer(Ep: np.ndarray, U: np.ndarray, D3: float, D4: float) -> dict | None:
    """Fit E(u,d) = a*U(u)^2 + b*D(d)^2 with D(2) = r*D(3), on per-pair medians, relative LSQ."""
    have = ~np.isnan(Ep)
    if have.sum() < 3 or len(set(PU[have])) < 2 or len(set(PD[have])) < 2:
        return None
    best = None
    for r in np.arange(1.50, 3.001, 0.005):
        Dk = {2: r * D3, 3: D3, 4: D4}
        X = np.array([U[u] ** 2 for u in PU[have]])
        Y = np.array([Dk[d] ** 2 for d in PD[have]])
        t = Ep[have]
        A = np.column_stack([X / t, Y / t])
        coef, *_ = np.linalg.lstsq(A, np.ones_like(t), rcond=None)
        if (coef <= 0).any():
            continue
        res = float(((A @ coef - 1.0) ** 2).sum())
        if best is None or res < best[0]:
            best = (res, float(r), float(coef[0]), float(coef[1]))
    if best is None:
        return None
    res, r, a, b = best
    return dict(r=r, a=a, b=b, rms_rel_resid=float(np.sqrt(res / have.sum())), n_pairs=int(have.sum()))


def stage_model() -> None:
    nu, nd, npid = native_pairs()
    depth = list(csv.DictReader((ROOT / "runs/hawk-handoff/depth.csv").open()))
    lw = np.array([float(r["layer_weight"]) for r in depth])
    up = np.array([[np.nan, np.nan] + [float(r[f"up{k}"]) for k in (2, 3, 4)] for r in depth])
    dn = np.array([[np.nan, np.nan, np.nan] + [float(r[f"down{k}"]) for k in (3, 4)] for r in depth])
    E, src = measured_table(nu, nd)
    measured = ~np.isnan(E).all(2)

    # Per-layer scale calibration on the 18 pilot layers. The L10/L40 union is held out of the fit so
    # L10 is an out-of-sample check of the interpolated curves.
    pilot_layers = sorted({l for (l, e), s in src.items() if s == "pilot"})
    fits = {}
    for l in pilot_layers:
        ex = [e for (ll, e), s in src.items() if ll == l and s == "pilot"]
        med = np.array([np.nanmedian(E[l, ex, p]) if np.isfinite(E[l, ex, p]).any() else np.nan
                        for p in range(len(PAIRS))])
        f = fit_layer(med, up[l], dn[l, 3], dn[l, 4])
        if f:
            f["median_E"] = med
            fits[l] = f
    fl = np.array(sorted(fits))
    grid = np.arange(N_LAYERS)
    la = np.interp(grid, fl, [np.log(fits[l]["a"]) for l in fl])
    lb = np.interp(grid, fl, [np.log(fits[l]["b"]) for l in fl])
    rr = np.interp(grid, fl, [fits[l]["r"] for l in fl])
    a, b = np.exp(la), np.exp(lb)
    D = np.stack([rr * dn[:, 3], dn[:, 3], dn[:, 4]], 1)                    # down widths 2,3,4
    Ul = np.stack([up[:, 2], up[:, 3], up[:, 4]], 1)
    rel2 = a[:, None] * Ul[:, PU - 2] ** 2 + b[:, None] * D[:, PD - 2] ** 2  # (63, 9)

    # Per-expert multipliers m_e (geometric mean of measured / model) and their spread.
    with np.errstate(invalid="ignore", divide="ignore"):
        logm_pair = np.log(E / rel2[:, None, :])
    logm = np.where(measured, np.nanmean(np.where(np.isfinite(logm_pair), logm_pair, np.nan), axis=2), 0.0)
    sig_layer = {}
    for l in range(N_LAYERS):
        v = logm[l, measured[l]]
        if len(v) >= 8:
            sig_layer[l] = float(1.4826 * np.median(np.abs(v - np.median(v))))
    sl = np.array(sorted(sig_layer))
    sigma = np.interp(grid, sl, [sig_layer[l] for l in sl])

    # Validation: L10 is not in the fit set.
    val = {}
    for l in (9, 39):
        ex = np.flatnonzero(measured[l])
        for p in (npid[l], PID[(2, 2)]):
            m = np.nanmedian(E[l, ex, p])
            val[f"L{l+1}_{PAIRS[p][0]}/{PAIRS[p][1]}"] = dict(measured_median=float(m), model=float(rel2[l, p]),
                                                             ratio=float(rel2[l, p] / m))

    # Exposure: gate^2 shares, equal-domain for work (fit rows only), pooled for tool, with a
    # source-group bootstrap stratified by domain for the UCB.
    rows = np.load(CACHE / "rows.npz", allow_pickle=False)
    role, group, domain, ntool = rows["role"], rows["group"], rows["domain"], rows["n_tool"]
    gw = np.load(CACHE / "g_work.npy", mmap_mode="r")
    gt = np.load(CACHE / "g_tool.npy", mmap_mode="r")
    fit_idx = np.flatnonzero(role == 0)
    labels = [str(x) for x in rows["labels"]]
    GW = np.asarray(gw[fit_idx]).reshape(len(fit_idx), -1).astype(np.float64)
    GT = np.asarray(gt[fit_idx]).reshape(len(fit_idx), -1).astype(np.float64)
    dom = domain[fit_idx]
    grp = group[fit_idx]

    def work_share(weights: np.ndarray) -> np.ndarray:             # weights (B, n_fit)
        out = np.zeros((len(weights), N_LAYERS, N_EXP))
        n = 0
        for d in labels:
            sel = np.flatnonzero(dom == d)
            if not len(sel):
                continue
            S = (weights[:, sel] @ GW[sel]).reshape(len(weights), N_LAYERS, N_EXP)
            out += S / np.maximum(S.sum(2, keepdims=True), 1e-30)
            n += 1
        return out / n

    def tool_share(weights: np.ndarray) -> np.ndarray:
        S = (weights @ GT).reshape(len(weights), N_LAYERS, N_EXP)
        return S / np.maximum(S.sum(2, keepdims=True), 1e-30)

    ones = np.ones((1, len(fit_idx)))
    x_work, x_tool = work_share(ones)[0], tool_share(ones)[0]
    rng = np.random.default_rng(20261214)
    B = 200
    W = np.zeros((B, len(fit_idx)))
    for d in labels:                         # resample source groups within each domain
        sel = np.flatnonzero(dom == d)
        if not len(sel):
            continue
        gids, inv = np.unique(grp[sel], return_inverse=True)
        draws = rng.integers(0, len(gids), size=(B, len(gids)))
        cnt = np.stack([np.bincount(dr, minlength=len(gids)) for dr in draws])
        W[:, sel] = cnt[:, inv]
    boot_w, boot_t = [], []
    for c in range(0, B, 25):
        boot_w.append(work_share(W[c:c + 25]))
        boot_t.append(tool_share(W[c:c + 25]))
    boot_w, boot_t = np.concatenate(boot_w), np.concatenate(boot_t)
    x_work_ucb = np.maximum(np.percentile(boot_w, 95, axis=0), x_work)
    x_tool_ucb = np.maximum(np.percentile(boot_t, 95, axis=0), x_tool)

    # Sessions for the CVaR tail: per-session, per-layer normalized tool exposure.
    def sessions(sel_role: int):
        idx = np.flatnonzero((role == sel_role) & (ntool >= MIN_TOOL_SESSION))
        X = np.asarray(gt[idx]).astype(np.float64)
        return idx, X / np.maximum(X.sum(2, keepdims=True), 1e-30)
    fit_sess, X_fit = sessions(0)
    dev_sess, X_dev = sessions(1)
    dev_idx = np.flatnonzero(role == 1)
    Sd = np.asarray(gw[dev_idx]).sum(0).astype(np.float64)
    St = np.asarray(gt[dev_idx]).sum(0).astype(np.float64)
    xd_work = Sd / Sd.sum(1, keepdims=True)
    xd_tool = St / St.sum(1, keepdims=True)

    np.savez_compressed(CACHE / "model.npz", lw=lw, rel2=rel2, E=E, measured=measured, logm=logm, sigma=sigma,
                        x_work=x_work, x_tool=x_tool, x_work_ucb=x_work_ucb, x_tool_ucb=x_tool_ucb,
                        xd_work=xd_work, xd_tool=xd_tool, X_fit=X_fit, X_dev=X_dev,
                        fit_sess=fit_sess, dev_sess=dev_sess, a=a, b=b, r=rr)

    asym = (a * Ul[:, 2] ** 2 + b * D[:, 1] ** 2) / (a * Ul[:, 1] ** 2 + b * D[:, 2] ** 2)   # E(4,3)/E(3,4)
    layers_out = []
    for l in range(N_LAYERS):
        ent = dict(layer=l + 1, native=f"{nu[l]}/{nd[l]}", layer_weight=float(lw[l]),
                   source="fit" if l in fits else "interpolated",
                   up_scale_a=float(a[l]), down_scale_b=float(b[l]), down2_over_down3=float(rr[l]),
                   e43_over_e34=float(asym[l]), sigma_log_multiplier=float(sigma[l]),
                   measured_experts=int(measured[l].sum()),
                   rel_rms={f"{u}/{d}": float(np.sqrt(rel2[l, PID[(u, d)]])) for u, d in PAIRS})
        if l in fits:
            f = fits[l]
            ent["fit"] = dict(rms_rel_resid=f["rms_rel_resid"], n_pairs=f["n_pairs"],
                              measured_vs_model={f"{PAIRS[p][0]}/{PAIRS[p][1]}": [float(np.sqrt(f["median_E"][p])),
                                                 float(np.sqrt(rel2[l, p]))]
                                                 for p in range(len(PAIRS)) if np.isfinite(f["median_E"][p])})
            mid = [e for (ll, e), s in src.items() if ll == l]
            if np.isfinite(E[l, mid, PID[(4, 3)]]).any() and np.isfinite(E[l, mid, PID[(3, 4)]]).any():
                ent["fit"]["measured_e43_over_e34"] = float(np.nanmedian(E[l, mid, PID[(4, 3)]]) /
                                                            np.nanmedian(E[l, mid, PID[(3, 4)]]))
        layers_out.append(ent)
    jdump(OUT / "error_model.json", dict(
        description=("Relative gate-weighted expert-output error power E(u,d) = a_l*U_l(u)^2 + b_l*D_l(d)^2. "
                     "U, D = Hawk depth.csv single-side RMS (other side BF16); D(2) = r_l*D(3). a_l, b_l, r_l "
                     "fitted per pilot layer to medians of our joint fresh-encode measurements (gated_sse/gated_ref), "
                     "interpolated linearly in layer index (log a, log b, r) elsewhere. rel_rms = sqrt(E)."),
        fit_layers=[int(l + 1) for l in fl], held_out_validation=val,
        measured_experts=int(measured.sum()),
        measured_by_source={s: sum(1 for v in src.values() if v == s) for s in ("pilot", "union")},
        exposure=dict(unit="gate^2 share within layer (fit rows only)", work="equal-domain over 38 fit domains, non-tool tokens",
                      tool="pooled <ctrl3>..<ctrl4> tokens", bootstrap=f"{B} source-group resamples stratified by domain",
                      ucb="95th percentile", fit_rows=int(len(fit_idx)), fit_tool_sessions=int(len(fit_sess)),
                      dev_tool_sessions=int(len(dev_sess))),
        uncertainty=dict(z=Z_UCB, sigma_measured_pair=SIGMA_MEAS, sigma_unmeasured_pair_of_measured_expert=SIGMA_MEAS_PAIR,
                         sigma_unmeasured_expert="per-layer robust log-sd of measured multipliers, interpolated"),
        layers=layers_out))
    log(f"model: {len(fits)} fit layers, {int(measured.sum())} measured experts; validation {val}")


# ------------------------------------------------------------------------------------- damage
class Damage:
    """Per (layer, expert, pair) predicted damage: depth weight x gate^2 share x relative error power."""

    def __init__(self, robust: bool = False, trust_rho: float | str | None = None):
        m = np.load(CACHE / "model.npz")
        self.m = m
        self.robust = robust
        nu, nd, self.npid = native_pairs()
        lw, rel2, E, measured = m["lw"], m["rel2"], m["E"], m["measured"]
        logm, sigma = m["logm"], m["sigma"]
        mean = np.exp(logm)[:, :, None] * rel2[:, None, :]
        mean = np.where(np.isnan(E), mean, E)
        sig = np.where(measured[:, :, None], SIGMA_MEAS_PAIR, sigma[:, None, None])
        sig = np.where(np.isnan(E), sig, SIGMA_MEAS)
        self.err = mean                                     # (63, 256, 9) mean relative error power
        self.err_ucb = mean * np.exp(Z_UCB * sig)
        lwb = lw[:, None, None]
        nat = self.npid[:, None]
        # Exposure used for decisions. Fit-side bootstrap UCB everywhere; a measured expert also keeps
        # the dev exposure its measurement was taken on ("use measured dE directly"), so a fit-cold /
        # dev-hot expert such as L40e155 is priced at what was actually observed. robust=True extends
        # max(fit UCB, dev) to every expert (dev then stops being an independent check).
        dev_x = {"work": m["xd_work"], "tool": m["xd_tool"]}
        self.x_dec = {}
        for s in ("work", "tool"):
            xu = m[f"x_{s}_ucb"]
            mx = np.maximum(xu, dev_x[s])
            self.x_dec[s] = mx if robust else np.where(measured, mx, xu)
        self.dm = {"work": lwb * m["x_work"][:, :, None] * mean, "tool": lwb * m["x_tool"][:, :, None] * mean}
        self.du = {s: lwb * self.x_dec[s][:, :, None] * self.err_ucb for s in ("work", "tool")}
        self.dd = {"work": lwb * m["xd_work"][:, :, None] * mean, "tool": lwb * m["xd_tool"][:, :, None] * mean}
        take = lambda a: np.take_along_axis(a, np.repeat(nat, N_EXP, 1)[:, :, None], 2)[:, :, 0]
        self.native_sum = {k: float(take(v).sum()) for k, v in self.dm.items()}
        self.native_sum_dev = {k: float(take(v).sum()) for k, v in self.dd.items()}
        # Single-expert UCB increment vs native, per slice, as a fraction of the slice's native total.
        nat_err_ucb = take(self.err_ucb)
        self.inc = {}
        for s, xu in self.x_dec.items():
            ratio = np.maximum(self.err_ucb - nat_err_ucb[:, :, None], 0.0)
            self.inc[s] = lw[:, None, None] * xu[:, :, None] * ratio / self.native_sum[s]
        self.allowed = (self.inc["work"] <= TAU_SINGLE) & (self.inc["tool"] <= TAU_SINGLE)
        self.cap_ok = self.allowed.copy()
        # Trust region: the additive proxy has no router-cascade term, so below-native widths are only
        # offered inside the envelope that end-to-end splices have tested: per layer, the coldest experts
        # holding at most trust_rho of the 70/30 fit gate^2 mix, and at most TRUST_MAX experts
        # (Job 2: <=128/layer down-only, ~18% exposure recommended; Exp 3: L10 up to 160, 64 best).
        self.trust_rho = trust_rho
        below = (PU + PD)[None, :] < (nu + nd)[:, None]                     # (63, 9) below native bits
        if trust_rho is not None:
            if trust_rho == "bands":
                rho = np.zeros(N_LAYERS)
                cnt = np.zeros(N_LAYERS, int)
                for a, b_, r_, n_ in TRUST_BANDS:
                    rho[a - 1:b_], cnt[a - 1:b_] = r_, n_
            else:
                rho = np.full(N_LAYERS, float(trust_rho))
                cnt = np.full(N_LAYERS, 128)
            mix = ALPHA_WORK * m["x_work"] + ALPHA_TOOL * m["x_tool"]
            order = np.argsort(mix, axis=1, kind="stable")
            cum = np.cumsum(np.take_along_axis(mix, order, 1), axis=1)
            ok_sorted = (cum <= rho[:, None]) & (np.arange(N_EXP)[None, :] < cnt[:, None])
            eligible = np.zeros_like(ok_sorted)
            np.put_along_axis(eligible, order, ok_sorted, axis=1)
            self.eligible = eligible
            self.allowed &= ~(below[:, None, :] & ~eligible[:, :, None])
        else:
            self.eligible = np.ones((N_LAYERS, N_EXP), bool)
        self.allowed[np.arange(N_LAYERS)[:, None], np.arange(N_EXP)[None, :], self.npid[:, None]] = True
        self.lw = lw

    def extend_envelope(self, u: np.ndarray, d: np.ndarray) -> int:
        """Add a built-and-scored schedule's demotions to the tested envelope: each expert it runs below
        native may take any pair at least as wide as it does there (single-expert caps still apply)."""
        bits = (u + d).astype(int)
        nu_, nd_, _ = native_pairs()
        below = bits < (nu_ + nd_)[:, None]
        new = below & ~self.eligible
        ok = (PU + PD)[None, None, :] >= bits[:, :, None]
        self.allowed |= new[:, :, None] & ok & self.cap_ok
        self.eligible |= below
        return int(new.sum())

    def objective(self, tail: np.ndarray | None = None, nu_tail: float = 0.0) -> np.ndarray:
        obj = ALPHA_WORK * self.du["work"] / self.native_sum["work"] + ALPHA_TOOL * self.du["tool"] / self.native_sum["tool"]
        if tail is not None and nu_tail > 0:
            t = self.lw[:, None, None] * tail[:, :, None] * self.err_ucb
            obj = obj + nu_tail * t / self.native_sum["tool"]
        return obj

    def indices(self, pid: np.ndarray) -> dict:
        g = lambda a: float(np.take_along_axis(a, pid[:, :, None], 2).sum())
        out = {f"fit_{s}": g(self.dm[s]) / self.native_sum[s] for s in ("work", "tool")}
        out.update({f"ucb_{s}": g(self.du[s]) / self.native_sum[s] for s in ("work", "tool")})
        out.update({f"dev_{s}": g(self.dd[s]) / self.native_sum_dev[s] for s in ("work", "tool")})
        return out

    def session_damage(self, pid: np.ndarray, X: np.ndarray) -> np.ndarray:
        e = np.take_along_axis(self.err, pid[:, :, None], 2)[:, :, 0]                 # (63, 256)
        return (X * (self.lw[:, None] * e)[None]).sum((1, 2))

    def cvar90(self, pid: np.ndarray, X: np.ndarray) -> tuple[float, np.ndarray]:
        nat = np.repeat(self.npid[:, None], N_EXP, 1)
        inc = self.session_damage(pid, X) - self.session_damage(nat, X)
        base = self.session_damage(nat, X).mean()
        k = max(1, int(np.ceil(0.10 * len(inc))))
        tail = np.argsort(-inc)[:k]
        return float(inc[tail].mean() / base), tail


# ------------------------------------------------------------------------------------- latency
class Latency:
    """63-layer step latency, mirrored_dyn dual-socket LPT, AVX-512 width-invariant decode.

    Same model as runs/gemini-overnight/residence_sim.py: per layer max(busiest GPU rank bytes /
    1.5 TB/s, CPU), CPU = 25 us dispatch + max over two mirrored sockets of max(bytes / 450 GB/s,
    decode), LPT over active CPU experts in descending cost; decode = (m<=1 ? m : 0.58 m) x
    2 x decode_unit, independent of K.
    """

    def __init__(self, tag: str):
        z = np.load(CACHE / f"mult_{tag}.npz")
        self.mult = {k: z[k] for k in z.files}
        self.sock_dec = 2.0 * float(np.load(CACHE / "train_cost.npz")["decode_unit"])

    def run(self, u, d, rank, cpu, cases=None) -> dict:
        mb = 4.0 * (u + d) + META_MIB
        res = {}
        for case in cases or self.mult:
            M = self.mult[case]
            B = M.shape[1]
            tot = np.zeros(B)
            for l in range(N_LAYERS):
                m = M[l].astype(np.float32)
                hit = m > 0
                g = hit & ~cpu[l]
                gpu = np.zeros(B)
                for r in range(4):
                    sel = (rank[l] == r) & ~cpu[l]
                    if sel.any():
                        gpu = np.maximum(gpu, g[:, sel] @ mb[l, sel] * (2**20 / GPU_BW))
                cl = cpu[l]
                if cl.any():
                    hm = m[:, cl]
                    act = hm > 0
                    bw = np.where(act, (mb[l, cl] * (2**20 / SOCK_BW))[None, :], 0.0)
                    dc = np.where(hm <= 1, hm, 0.58 * hm) * self.sock_dec
                    cost = np.maximum(bw, dc)
                    order = np.argsort(-cost, axis=1, kind="stable")
                    kmax = int(act.sum(1).max())
                    bw = np.take_along_axis(bw, order[:, :kmax], 1)
                    dc = np.take_along_axis(dc, order[:, :kmax], 1)
                    b0 = np.zeros(B); d0 = np.zeros(B); b1 = np.zeros(B); d1 = np.zeros(B)
                    for k in range(kmax):
                        t0 = np.maximum(b0 + bw[:, k], d0 + dc[:, k])
                        t1 = np.maximum(b1 + bw[:, k], d1 + dc[:, k])
                        go0 = t0 <= t1
                        b0 += np.where(go0, bw[:, k], 0); d0 += np.where(go0, dc[:, k], 0)
                        b1 += np.where(go0, 0, bw[:, k]); d1 += np.where(go0, 0, dc[:, k])
                    cpu_us = np.where(act.any(1), DISP_US + np.maximum(np.maximum(b0, d0), np.maximum(b1, d1)), 0.0)
                else:
                    cpu_us = np.zeros(B)
                tot += np.maximum(gpu, cpu_us)
            res[case] = (float(tot.mean() / 1000), float(np.percentile(tot, 95) / 1000))
        return res


# ------------------------------------------------------------------------------------- solver
def subsets(k: int) -> list[tuple[int, ...]]:
    return [s for n in range(1, k + 1) for s in itertools.combinations(range(len(PAIRS)), n)]


class Solver:
    """Lagrangian relaxation of
        min  sum_e obj[e, pair_e]                                   (UCB work/tool damage, + CVaR tail)
        s.t. GPU MiB on rank r <= cap  (each r)                      price lambda_r
             step latency <= budget                                  price mu on per-expert time proxies
             <= K distinct (u,d) pairs among GPU-resident experts per layer  (exact enumeration)
             single-expert UCB caps and the tested envelope          (options removed)
    Given prices, each layer is solved exactly: enumerate every legal pair set, let each expert take
    its best GPU option inside the set or its best CPU option (any pair). Prices are found by
    bisection; a greedy pass then fills leftover GPU room within the chosen pair sets.
    With `fixed` set, residence is held and only widths are chosen (the width step of
    optimize_one). Free residence with this linear latency price was tried and lost to the nested
    placement heuristic, because step time is a per-layer max(GPU, CPU) that a uniform price misses.
    """

    def __init__(self, dmg: Damage, rank: np.ndarray, act: np.ndarray, dec: np.ndarray, k_pairs: int):
        self.dmg, self.rank, self.k = dmg, rank, k_pairs
        self.sets = subsets(k_pairs)
        self.setmask = np.zeros((len(self.sets), len(PAIRS)), bool)
        for i, s in enumerate(self.sets):
            self.setmask[i, list(s)] = True
        self.lat_gpu = act[:, :, None] * MB_PAIR[None, None, :] * (2**20 / GPU_BW)
        self.lat_cpu = np.maximum(act[:, :, None] * MB_PAIR[None, None, :] * (2**20 / (2 * SOCK_BW)),
                                  dec[:, :, None])
        self.bad = np.where(dmg.allowed, 0.0, np.inf)
        self.fixed: np.ndarray | None = None      # residence held fixed (True = CPU) when set
        self.set_objective(dmg.objective())

    def set_objective(self, obj: np.ndarray) -> None:
        self.obj = obj + self.bad

    def solve(self, lam: np.ndarray, mu: float) -> tuple[np.ndarray, np.ndarray, list]:
        pid = np.zeros((N_LAYERS, N_EXP), np.int64)
        cpu = np.zeros((N_LAYERS, N_EXP), bool)
        chosen = []
        big = 1e30
        value = 0.0
        for l in range(N_LAYERS):
            g = self.obj[l] + lam[self.rank[l]][:, None] * MB_PAIR[None, :] + mu * self.lat_gpu[l]
            c = self.obj[l] + mu * self.lat_cpu[l]
            if self.fixed is not None:
                c = np.where(self.fixed[l][:, None], c, big)
                g = np.where(self.fixed[l][:, None], big, g)
            cbest, carg = c.min(1), c.argmin(1)
            gm = np.where(self.setmask[:, None, :], g[None, :, :], big)          # (nS, 256, 9)
            gbest = gm.min(2)
            tot = np.minimum(gbest, cbest[None, :]).sum(1)
            s = int(tot.argmin())
            value += float(tot[s])
            gb, ga = gbest[s], gm[s].argmin(1)
            on_cpu = cbest < gb
            pid[l] = np.where(on_cpu, carg, ga)
            cpu[l] = on_cpu
            chosen.append(self.sets[s])
        self.last_value = value                       # Lagrangian value at these prices (exact per layer)
        return pid, cpu, chosen

    def gpu_mib(self, pid, cpu) -> np.ndarray:
        mb = MB_PAIR[pid] * ~cpu
        return np.array([mb[self.rank == r].sum() for r in range(4)])

    def fit_cap(self, cap: float, mu: float, lam0: np.ndarray | None = None):
        lim = cap * 1024.0
        lam = np.zeros(4) if lam0 is None else lam0.copy()

        def over(t: np.ndarray, r: int) -> bool:
            return bool(self.gpu_mib(*self.solve(t, mu)[:2])[r] > lim)

        for _ in range(6):                                   # coordinate-wise price search per rank
            old = lam.copy()
            for r in range(4):
                t = lam.copy()
                t[r] = 0.0
                if not over(t, r):
                    lam[r] = 0.0
                    continue
                hi = max(lam[r], 1e-8)
                t[r] = hi
                while over(t, r):
                    hi *= 4.0
                    t[r] = hi
                lo = hi / 4.0
                t[r] = lo
                while not over(t, r):                        # warm start was above the needed price
                    hi, lo = lo, lo / 4.0
                    t[r] = lo
                for _ in range(24):
                    mid = float(np.sqrt(lo * hi))
                    t[r] = mid
                    if over(t, r):
                        lo = mid
                    else:
                        hi = mid
                    if hi / lo < 1.003:
                        break
                lam[r] = hi
            if np.allclose(lam, old, rtol=1e-2, atol=0.0):
                break
        pid, cpu, chosen = self.solve(lam, mu)
        # Coordinate pricing can end with a rank slightly over: another rank's price change moved a
        # layer's pair set. Raise only the offending ranks' prices until every rank fits.
        for _ in range(200):
            over_r = self.gpu_mib(pid, cpu) > lim + 1e-6
            if not over_r.any():
                break
            lam = np.where(over_r, np.maximum(lam * 1.05, 1e-8), lam)
            pid, cpu, chosen = self.solve(lam, mu)
        assert (self.gpu_mib(pid, cpu) <= lim + 1e-6).all(), "cap violated after pricing"
        pid, cpu = self.fill(pid, cpu, chosen, lim, mu)
        return pid, cpu, chosen, lam

    def fill(self, pid, cpu, chosen, lim, mu):
        """Spend leftover GPU room on the best cost reduction per MiB, keeping each layer's pair set."""
        pid, cpu = pid.copy(), cpu.copy()
        for r in range(4):
            room = lim - self.gpu_mib(pid, cpu)[r]
            cand = []
            for l in range(N_LAYERS):
                S = list(chosen[l])
                for e in np.flatnonzero(self.rank[l] == r):
                    if self.fixed is not None and self.fixed[l, e]:
                        continue
                    cur = self.obj[l, e, pid[l, e]] + mu * (self.lat_cpu if cpu[l, e] else self.lat_gpu)[l, e, pid[l, e]]
                    cur_mb = 0.0 if cpu[l, e] else MB_PAIR[pid[l, e]]
                    for p in S:
                        new = self.obj[l, e, p] + mu * self.lat_gpu[l, e, p]
                        dmb = MB_PAIR[p] - cur_mb
                        if new < cur - 1e-15 and dmb > 0:
                            cand.append(((new - cur) / dmb, l, e, p, dmb))
            cand.sort()
            done = set()
            for ratio, l, e, p, dmb in cand:
                if (l, e) in done or dmb > room:
                    continue
                cur_mb = 0.0 if cpu[l, e] else MB_PAIR[pid[l, e]]
                if abs((MB_PAIR[p] - cur_mb) - dmb) > 1e-9:
                    continue
                pid[l, e], cpu[l, e] = p, False
                room -= dmb
                done.add((l, e))
        return pid, cpu


def place_nested(u, d, rank, act, dec, caps):
    sys.path.insert(0, str(ROOT / "tools"))
    import gemini_test2_cpu as g2
    mb = 4.0 * (u + d) + META_MIB
    return g2.build_nested_cost(rank, mb, act, dec, sorted(set(list(caps) + [78, 80])))


def to_ud(pid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return PU[pid].astype(np.int32), PD[pid].astype(np.int32)


def to_pid(u: np.ndarray, d: np.ndarray) -> np.ndarray:
    return ((u - 2) * 3 + (d - 2)).astype(np.int64)


def save_map(name: str, cap: int, u, d, rank, cpu, **extra) -> None:
    MAPS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MAPS / f"{name}_{cap}.npz", u=u.astype(np.int8), d=d.astype(np.int8),
                        rank=rank.astype(np.int8), cpu=cpu, **extra)


def optimize_one(dmg: Damage, cap: int, k: int, rank, act, dec, lat_fit: "Latency", budget: dict,
                 cvar_ctrl: float, cpu0: np.ndarray, rounds: int = 3) -> dict:
    """Block-coordinate solve of (u, d, residence) for one GPU cap, pair menu and latency budget.

    Residence step: the latency-aware nested placement heuristic (residence_sim.py's placement),
    which balances CPU against GPU time layer by layer. Width step: with residence fixed, an exact
    per-layer pair-set enumeration under per-rank GPU byte prices, the trust region and the single-
    expert UCB caps; CPU-resident experts take any allowed pair. A latency price mu on per-expert
    byte/decode proxies is raised until the simulated fit-side step latency meets the budget.
    Start from the control's placement, alternate, keep the best feasible schedule, then tilt the
    tool term toward the accumulated CVaR-90 tail sessions.
    """
    t0 = time.time()
    sol = Solver(dmg, rank, act, dec, k)
    trace: list[dict] = []
    X = dmg.m["X_fit"]

    def run(mu, lam0, fixed):
        sol.fixed = fixed
        pid, c, chosen, lam = sol.fit_cap(cap, mu, lam0)
        u, d = to_ud(pid)
        lat = lat_fit.run(u, d, rank, c, CASES_FIT)
        ok = all(lat[cs][0] <= budget[cs][0] * 1.0005 for cs in CASES_FIT)
        return dict(pid=pid, cpu=c, chosen=chosen, lam=lam, lat=lat, ok=ok)

    def find_mu(mu0: float, lam0, fixed) -> dict:
        """Smallest latency price >= mu0 whose fit-side step latency meets the budget."""
        res = run(mu0, lam0, fixed)
        trace.append(dict(mu=mu0, ok=res["ok"], lat={k_: v[0] for k_, v in res["lat"].items()}))
        if res["ok"]:
            return dict(res, mu=mu0)
        lo, hi = mu0, max(2.0 * mu0, 1e-7)
        while True:
            res = run(hi, res["lam"], fixed)
            trace.append(dict(mu=hi, ok=res["ok"], lat={k_: v[0] for k_, v in res["lat"].items()}))
            if res["ok"]:
                best = dict(res, mu=hi)
                break
            lo, hi = hi, hi * 8.0
            if hi > 1.0:
                return dict(res, mu=hi)                 # infeasible at this placement; caller checks ok
        for _ in range(7):
            mid = float(np.sqrt(hi * lo)) if lo > 0 else hi / 8.0
            res = run(mid, best["lam"], fixed)
            trace.append(dict(mu=mid, ok=res["ok"], lat={k_: v[0] for k_, v in res["lat"].items()}))
            if res["ok"]:
                hi, best = mid, dict(res, mu=mid)
            else:
                lo = mid
            if lo > 0 and hi / lo < 1.3:
                break
        return best

    base_obj = sol.obj.copy()
    score = lambda pid: float(np.take_along_axis(base_obj, pid[:, :, None], 2).sum())
    cpu, best, last = cpu0.copy(), None, None
    for it in range(rounds):
        res = find_mu(0.0, None if last is None else last["lam"], cpu)
        res["obj"] = score(res["pid"])
        trace.append(dict(round=it, obj=res["obj"], ok=res["ok"], n_cpu=int(cpu.sum())))
        if res["ok"] and (best is None or res["obj"] < best["obj"]):
            best = res
        last = res
        u, d = to_ud(res["pid"])
        new_cpu = place_nested(u, d, rank, act, dec, [cap])[cap]
        if np.array_equal(new_cpu, cpu):
            break
        cpu = new_cpu
    if best is None:
        best = last
    best["nu"] = 0.0
    best["cvar"], tail = dmg.cvar90(best["pid"], X)
    tails = set(tail.tolist())
    for nu_try in (0.5, 2.0, 8.0, 32.0):
        if best["cvar"] <= cvar_ctrl:
            break
        sol.set_objective(dmg.objective(X[sorted(tails)].mean(0), nu_try))
        res = find_mu(best["mu"], best["lam"], best["cpu"])
        cv, tail = dmg.cvar90(res["pid"], X)
        tails |= set(tail.tolist())
        trace.append(dict(nu=nu_try, cvar=cv, ok=res["ok"], obj=score(res["pid"])))
        if res["ok"] and cv < best["cvar"]:
            best = dict(res, nu=nu_try, cvar=cv, obj=score(res["pid"]))
    sol.set_objective(dmg.objective())
    return dict(best, cvar_met=bool(best["cvar"] <= cvar_ctrl), trace=trace, seconds=round(time.time() - t0, 1))


def baselines(caps: list[int], save: bool = True):
    """cap160, its CPU-restored control, ep4 2.9 and native 3.25, each placed with the nested
    pressure heuristic used by residence_sim.py. Returns per-cap control data for the optimizer."""
    sys.path.insert(0, str(ROOT / "tools"))
    tc = np.load(CACHE / "train_cost.npz")
    act, dec = tc["act"], tc["dec"]
    nu, nd, _ = native_pairs()
    nat_u, nat_d = np.repeat(nu[:, None], N_EXP, 1), np.repeat(nd[:, None], N_EXP, 1)
    z = np.load(ROOT / "runs/elastic-290/cap160.npz")
    cu, cd, crank = z["u"].astype(np.int32), z["d"].astype(np.int32), z["rank"].astype(np.int64)
    e4 = np.load(STUDY / "ep4-replay/2.9.npz")
    eu, ed, erank = e4["u"].astype(np.int32), e4["d"].astype(np.int32), e4["anti"].astype(np.int64)
    m_cap = place_nested(cu, cd, crank, act, dec, caps)
    m_e4 = place_nested(eu, ed, erank, act, dec, caps)
    m_nat = place_nested(nat_u, nat_d, crank, act, dec, caps)
    out = {}
    for cap in caps:
        cpu = m_cap[cap]
        ru, rd = np.where(cpu, nat_u, cu), np.where(cpu, nat_d, cd)
        if save:
            save_map("cap160", cap, cu, cd, crank, cpu)
            save_map("cap160_cpu_restored", cap, ru, rd, crank, cpu)
            save_map("ep4_2.9", cap, eu, ed, erank, m_e4[cap])
            save_map("native_3.25", cap, nat_u, nat_d, crank, m_nat[cap])
        out[cap] = dict(cap160=(cu, cd, cpu), control=(ru, rd, cpu))
    return crank, act, dec, out


def stage_optimize(caps: list[int], menus: list[int], robust: bool = False,
                   trust_rho: float | str | None = TRUST_RHO) -> None:
    dmg = Damage(robust, trust_rho)
    crank, act, dec, base = baselines(caps, save=not robust and trust_rho == "bands")
    lat_fit = Latency("fit")
    suffix = ("_robust" if robust else "") + ("_notrust" if trust_rho is None else
                                              "" if trust_rho == "bands" else f"_rho{round(100 * float(trust_rho))}")
    log_rows = []
    for cap in caps:
        ru, rd, cpu = base[cap]["control"]
        budget = lat_fit.run(ru, rd, crank, cpu, CASES_FIT)
        cvar_ctrl, _ = dmg.cvar90(to_pid(ru, rd), dmg.m["X_fit"])
        log(f"cap {cap}: control fit latency {({k: round(v[0], 2) for k, v in budget.items()})}, control tool CVaR90 {cvar_ctrl:.4f}")
        for k in menus:
            r = optimize_one(dmg, cap, k, crank, act, dec, lat_fit, budget, cvar_ctrl, cpu)
            u, d = to_ud(r["pid"])
            save_map(f"residence_dp_{k}pair{suffix}", cap, u, d, crank, r["cpu"], lam=r["lam"], mu=r["mu"],
                     nu=r["nu"], gpu_sets=np.array([list(s) + [-1] * (3 - len(s)) for s in r["chosen"]], dtype=np.int8))
            log_rows.append(dict(cap=cap, menu=k, robust=robust, trust_rho=trust_rho, mu=r["mu"], nu=r["nu"],
                                 lam=r["lam"].tolist(), cvar_fit=r["cvar"], cvar_ctrl=cvar_ctrl, fit_latency=r["lat"],
                                 budget=budget, latency_ok=r["ok"], cvar_met=r["cvar_met"], seconds=r["seconds"],
                                 trace=r["trace"]))
            log(f"cap {cap} {k}-pair{suffix}: mu={r['mu']:.3g} nu={r['nu']} cvar {r['cvar']:.4f} (ctrl {cvar_ctrl:.4f}) "
                f"lat {({k_: round(v[0], 2) for k_, v in r['lat'].items()})} ok={r['ok']} [{r['seconds']:.0f}s]")
            jdump(OUT / f"optimizer_log{suffix}.json", log_rows)


def stage_frontier(caps: list[int], factors=(1.00, 1.05, 1.10, 1.20)) -> None:
    """Quality vs latency at fixed GPU caps: 3-pair, trust region on, latency budget = cap160's
    fit-side step latency x factor (all cases). Scored with the same dev metrics as `evaluate`."""
    dmg = Damage(False, TRUST_RHO)
    crank, act, dec, base = baselines(caps, save=False)
    lat_fit, lat_dev = Latency("fit"), Latency("dev")
    rows = []
    for cap in caps:
        cu, cd, cpu0 = base[cap]["cap160"]
        ref = lat_fit.run(cu, cd, crank, cpu0, CASES_FIT)
        ru, rd, cpu_ctrl = base[cap]["control"]
        cvar_ctrl, _ = dmg.cvar90(to_pid(ru, rd), dmg.m["X_fit"])
        for f in factors:
            budget = {k: (v[0] * f, v[1]) for k, v in ref.items()}
            r = optimize_one(dmg, cap, 3, crank, act, dec, lat_fit, budget, cvar_ctrl, cpu_ctrl)
            u, d = to_ud(r["pid"])
            save_map(f"frontier_3pair_x{f:.2f}", cap, u, d, crank, r["cpu"])
            idx = dmg.indices(r["pid"])
            lat = lat_dev.run(u, d, crank, r["cpu"], CASES_DEV)
            row = dict(cap_GiB=cap, latency_budget_vs_cap160=f, latency_ok=r["ok"], cvar_met=r["cvar_met"],
                       **{k: round(v, 4) for k, v in idx.items()},
                       tool_cvar90_fit=round(r["cvar"], 4), tool_cvar90_dev=round(dmg.cvar90(r["pid"], dmg.m["X_dev"])[0], 4),
                       cpu_resident_GiB=round(float((MB_PAIR[r["pid"]] * r["cpu"]).sum() / 1024), 2),
                       **{f"{cs}_mean_ms": round(lat[cs][0], 3) for cs in CASES_DEV})
            rows.append(row)
            log(f"frontier cap {cap} x{f:.2f}: work {row['fit_work']:.3f} tool {row['fit_tool']:.3f} "
                f"dev C1T9 {row['C1T9_mean_ms']} C8T9 {row['C8T9_mean_ms']}")
    with (OUT / "frontier.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

# ------------------------------------------------------------------------------------- pure VRAM
# Zero-offload builds (HawkBearPig's DGPP nodes, any all-GPU EP/TP deployment): every expert is
# GPU-resident and the only byte constraint is the total routed trellis budget, in matrix-bits of
# 4 MiB (one bit on one 8192 x 4096 projection).
VRAM_BUDGETS = {"2.75": 88704, "2.90": 93536, "3.08": 98560}       # 346.5 / 365.375 / 385 GiB


def hbp_v2_widths() -> tuple[np.ndarray, np.ndarray]:
    """Per-expert widths of HawkBearPig/Ergo-EXL3-3.08bpw-v2 from its public config (385 GiB routed)."""
    w = json.loads((ROOT / "runs/hbp-v2-ref/config.json").read_text())["quantization_config"]["widths"]
    full = lambda rows: np.array([r if isinstance(r, list) else [r] * N_EXP for r in rows[1:]], dtype=np.int32)
    return full(w["expert_up"]), full(w["expert_down"])


def vram_references() -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    e275 = np.load(STUDY / "ep4-replay/2.75.npz")
    e29 = np.load(STUDY / "ep4-replay/2.9.npz")
    z = np.load(ROOT / "runs/elastic-290/cap160.npz")
    refs = {"2.75": [("ep4_2.75", e275["u"], e275["d"])],
            "2.90": [("cap160", z["u"], z["d"]), ("ep4_2.9", e29["u"], e29["d"])],
            "3.08": [("hbp_v2", *hbp_v2_widths())]}
    for key, items in refs.items():
        for name, u, d in items:
            assert int((u + d).sum()) == VRAM_BUDGETS[key], (name, int((u + d).sum()))
    return refs


def optimize_vram(dmg: Damage, units: int, k: int, cvar_ref: float, per_tok: np.ndarray,
                  speed_ref: float | None = None) -> dict:
    """All experts on GPU; one total trellis budget; exact per-layer pair-set enumeration under a
    byte price, greedy fill of leftover bits, then the same CVaR-90 tail tilt. With speed_ref, the
    expected routed MiB read per token (per_tok = expected expert hits per token) is also held at or
    below the reference's, with its own price found by bisection. Reports the Lagrangian duality
    gap (primal minus the dual bound at the final prices) as a fraction of the primal."""
    t0 = time.time()
    rank0 = np.zeros((N_LAYERS, N_EXP), np.int64)
    sol = Solver(dmg, rank0, per_tok * (GPU_BW / 2**20), np.zeros((N_LAYERS, N_EXP)), k)   # lat_gpu = MiB/token
    sol.fixed = np.zeros((N_LAYERS, N_EXP), bool)
    cap = (units * 4.0 + N_LAYERS * N_EXP * META_MIB) / 1024.0      # same budget incl. constant metadata
    X = dmg.m["X_fit"]
    speed = lambda pid: float((per_tok * MB_PAIR[pid]).sum())
    trace = []

    def at(mu, lam0):
        pid, _, chosen, lam = sol.fit_cap(cap, mu, lam0)
        assert int((PU[pid] + PD[pid]).sum()) <= units
        return dict(pid=pid, chosen=chosen, lam=lam, mu=mu)

    def run(lam0=None):
        res = at(0.0, lam0)
        if speed_ref is not None and speed(res["pid"]) > speed_ref:
            lo, hi = 0.0, 1e-5
            while True:
                res = at(hi, res["lam"])
                if speed(res["pid"]) <= speed_ref:
                    break
                lo, hi = hi, hi * 4.0
            best = res
            for _ in range(30):
                mid = float(np.sqrt(lo * hi)) if lo > 0 else hi / 4.0
                r = at(mid, best["lam"])
                if speed(r["pid"]) <= speed_ref:
                    hi, best = mid, r
                else:
                    lo = mid
                if lo > 0 and hi / lo < 1.001:
                    break
            res = best
        sol.solve(res["lam"], res["mu"])
        dual = sol.last_value - res["lam"][0] * cap * 1024.0 - res["mu"] * (speed_ref or 0.0)
        primal = float(np.take_along_axis(sol.obj, res["pid"][:, :, None], 2).sum())
        res["gap"] = (primal - dual) / abs(primal)
        res["speed"] = speed(res["pid"])
        return res

    best = run()
    best["nu"] = 0.0
    best["cvar"], tail = dmg.cvar90(best["pid"], X)
    tails = set(tail.tolist())
    trace.append(dict(nu=0.0, cvar=best["cvar"], gap=best["gap"], mu=best["mu"]))
    for nu_try in (0.5, 2.0, 8.0, 32.0):
        if best["cvar"] <= cvar_ref:
            break
        sol.set_objective(dmg.objective(X[sorted(tails)].mean(0), nu_try))
        res = run(best["lam"])
        cv, tail = dmg.cvar90(res["pid"], X)
        tails |= set(tail.tolist())
        trace.append(dict(nu=nu_try, cvar=cv, gap=res["gap"], mu=res["mu"]))
        if cv < best["cvar"]:
            best = dict(res, nu=nu_try, cvar=cv)
    return dict(best, cvar_met=bool(best["cvar"] <= cvar_ref), trace=trace, seconds=round(time.time() - t0, 1))


def stage_vram(budgets: list[str], menus: list[int]) -> None:
    refs = vram_references()
    per_tok = 8.0 * routed_dispatch()
    no_cpu = np.zeros((N_LAYERS, N_EXP), bool)
    log_rows = []
    for key in budgets:
        units = VRAM_BUDGETS[key]
        dmg = Damage(False, TRUST_RHO)
        added = sum(dmg.extend_envelope(u.astype(np.int64), d.astype(np.int64)) for _, u, d in refs[key])
        for name, u, d in refs[key]:
            save_map(f"vram_{name}", key, u, d, no_cpu.astype(np.int64), no_cpu)
        ref_name, ru, rd = refs[key][0]
        ref_pid = to_pid(ru.astype(np.int64), rd.astype(np.int64))
        cvar_ref, _ = dmg.cvar90(ref_pid, dmg.m["X_fit"])
        speed_ref = float((per_tok * MB_PAIR[ref_pid]).sum())
        log(f"vram {key}: envelope + {added} reference demotions; ref {ref_name} CVaR {cvar_ref:.4f}, "
            f"{speed_ref:.1f} MiB/token incl. metadata")
        for k in menus:
            for tag, sref in (("", None), ("_speedmatch", speed_ref)):
                r = optimize_vram(dmg, units, k, cvar_ref, per_tok, sref)
                u, d = to_ud(r["pid"])
                save_map(f"vram_residence_dp_{k}pair{tag}", key, u, d, no_cpu.astype(np.int64), no_cpu,
                         lam=r["lam"], mu=r["mu"], nu=r["nu"],
                         gpu_sets=np.array([list(s) + [-1] * (3 - len(s)) for s in r["chosen"]], dtype=np.int8))
                log_rows.append(dict(budget_bpw=key, units=units, menu=k, speed_matched=sref is not None,
                                     reference=ref_name, envelope_added=added, cvar_fit=r["cvar"], cvar_ref=cvar_ref,
                                     cvar_met=r["cvar_met"], nu=r["nu"], mu=r["mu"], MiB_per_token=r["speed"],
                                     MiB_per_token_ref=speed_ref, duality_gap=r["gap"], lam=r["lam"].tolist(),
                                     seconds=r["seconds"], trace=r["trace"]))
                log(f"vram {key} ({units * 4 / 1024:.3f} GiB) {k}-pair{tag}: cvar {r['cvar']:.4f} (ref {cvar_ref:.4f}) "
                    f"MiB/tok {r['speed']:.1f} (ref {speed_ref:.1f}) nu={r['nu']} gap={r['gap']:.2e} [{r['seconds']:.0f}s]")
                jdump(OUT / "optimizer_log_vram.json", log_rows)


# ------------------------------------------------------------------------------------- evaluate
SCHEDULES = ["ep4_2.9", "cap160", "cap160_cpu_restored", "native_3.25", "residence_dp_2pair", "residence_dp_3pair",
             "residence_dp_3pair_robust", "residence_dp_3pair_notrust"]


VRAM_SCHEDULES = ["ep4_2.75", "cap160", "ep4_2.9", "hbp_v2", "residence_dp_2pair", "residence_dp_3pair",
                  "residence_dp_2pair_speedmatch", "residence_dp_3pair_speedmatch"]


def routed_dispatch() -> np.ndarray:
    """Fit-side 70/30 (equal-domain work / tool) routing count share per layer, for bytes per token."""
    z = np.load(ROOT / "runs/night-design/stats.npz")
    share = lambda a: a / np.maximum(a.sum(-1, keepdims=True), 1e-30)
    return ALPHA_WORK * share(z["parts"][:, 0]).mean(1) + ALPHA_TOOL * share(z["tools"][:, 0])


def schedule_row(dmg: Damage, dispatch, u, d, cpu, nu, nd) -> dict:
    pid = to_pid(u, d)
    nbits = u + d
    natb = (nu + nd)[:, None]
    gp = [len({(int(a), int(b)) for a, b in zip(u[l][~cpu[l]], d[l][~cpu[l]])}) for l in range(N_LAYERS)]
    idx = dmg.indices(pid)
    return dict(routed_total_GiB=round(float(nbits.sum() / 256), 3),
                routed_bpw=round(float(nbits.sum() / (2 * N_LAYERS * N_EXP)), 4),
                routed_MiB_per_token=round(float((8 * dispatch * 4.0 * nbits).sum()), 1),
                n_cpu=int(cpu.sum()), n_22=int(((u == 2) & (d == 2)).sum()),
                n_22_gpu=int(((u == 2) & (d == 2) & ~cpu).sum()),
                n_below_native=int((nbits < natb).sum()), n_above_native=int((nbits > natb).sum()),
                n_cpu_above_native=int(((nbits > natb) & cpu).sum()),
                max_gpu_pairs_per_layer=int(max(gp)),
                **{k: round(v, 4) for k, v in idx.items()},
                tool_cvar90_fit=round(dmg.cvar90(pid, dmg.m["X_fit"])[0], 4),
                tool_cvar90_dev=round(dmg.cvar90(pid, dmg.m["X_dev"])[0], 4),
                L40e155=f"{u[39,155]}/{d[39,155]}{'c' if cpu[39,155] else 'g'}",
                L10e021=f"{u[9,21]}/{d[9,21]}{'c' if cpu[9,21] else 'g'}")


def stage_evaluate(caps: list[int]) -> None:
    dmg = Damage()
    lat_dev = Latency("dev")
    nu, nd, npid = native_pairs()
    dispatch = routed_dispatch()
    rows = []
    for cap in caps:
        for name in SCHEDULES:
            f = MAPS / f"{name}_{cap}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            u, d, rank, cpu = z["u"].astype(np.int32), z["d"].astype(np.int32), z["rank"].astype(np.int64), z["cpu"]
            mb = 4.0 * (u + d) + META_MIB
            gpu_r = np.array([mb[(rank == r) & ~cpu].sum() for r in range(4)]) / 1024
            lat = lat_dev.run(u, d, rank, cpu, CASES_DEV)
            row = dict(mode="pandora_residence", schedule=name, cap_GiB=cap, budget_bpw="",
                       gpu_GiB_max_rank=round(gpu_r.max(), 3), gpu_GiB_mean_rank=round(gpu_r.mean(), 3),
                       cpu_resident_GiB=round(float(mb[cpu].sum() / 1024), 2),
                       host_ram_mirrored_GiB=round(float(2 * mb[cpu].sum() / 1024), 2),
                       **schedule_row(dmg, dispatch, u, d, cpu, nu, nd))
            for cs in CASES_DEV:
                row[f"{cs}_mean_ms"] = round(lat[cs][0], 3)
                row[f"{cs}_p95_ms"] = round(lat[cs][1], 3)
            rows.append(row)
            log(f"eval {name} @ {cap}: tool {row['fit_tool']:.3f} work {row['fit_work']:.3f} "
                f"C1T9 {row['C1T9_mean_ms']} C8T9 {row['C8T9_mean_ms']}")
    for key in VRAM_BUDGETS:
        for name in VRAM_SCHEDULES:
            f = MAPS / f"vram_{name}_{key}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            u, d, cpu = z["u"].astype(np.int32), z["d"].astype(np.int32), z["cpu"]
            row = dict(mode="pure_vram", schedule=name, cap_GiB="", budget_bpw=key,
                       **schedule_row(dmg, dispatch, u, d, cpu, nu, nd))
            rows.append(row)
            log(f"eval vram {name} @ {key}: tool {row['fit_tool']:.3f} work {row['fit_work']:.3f} "
                f"MiB/token {row['routed_MiB_per_token']}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n", restval="")
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------- spot checks
def stage_spotchecks(caps: list[int], top: int = 64) -> None:
    """GPU-resident experts on the demotion margin of the residence DP, ranked by how much an
    expert measurement could move the decision: (UCB - mean increment) / Lagrangian margin."""
    dmg = Damage(False, TRUST_RHO)
    tc = np.load(CACHE / "train_cost.npz")
    nu, nd, npid = native_pairs()
    natb = (nu + nd)
    out = {}
    for cap in caps:
        f = MAPS / f"residence_dp_3pair_{cap}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        u, d, rank, cpu, lam, mu = z["u"], z["d"], z["rank"].astype(np.int64), z["cpu"], z["lam"], float(z["mu"])
        sets = [tuple(int(p) for p in s if p >= 0) for s in z["gpu_sets"]]
        sol = Solver(dmg, rank, tc["act"], tc["dec"], 3)
        pid = to_pid(u.astype(np.int64), d.astype(np.int64))
        nu_t = float(z["nu"])
        if nu_t > 0:                                   # same tail tilt the optimizer ended with
            _, tail = dmg.cvar90(pid, dmg.m["X_fit"])
            sol.set_objective(dmg.objective(dmg.m["X_fit"][tail].mean(0), nu_t))
        mean_obj = ALPHA_WORK * dmg.dm["work"] / dmg.native_sum["work"] + ALPHA_TOOL * dmg.dm["tool"] / dmg.native_sum["tool"]
        cand = []
        for l in range(N_LAYERS):
            S = list(sets[l]) or [npid[l]]
            for e in np.flatnonzero(~cpu[l]):
                g = sol.obj[l, e] + lam[rank[l, e]] * MB_PAIR + mu * sol.lat_gpu[l, e]
                dem = [p for p in S if PU[p] + PD[p] < natb[l]]
                keep = [p for p in S if PU[p] + PD[p] >= natb[l]] + [None]
                bd = min(dem, key=lambda p: g[p]) if dem else None
                c_keep = min([g[p] for p in keep if p is not None] +
                             [float((sol.obj[l, e] + mu * sol.lat_cpu[l, e]).min())])
                if bd is None or not np.isfinite(g[bd]):
                    continue
                margin = abs(g[bd] - c_keep)
                inc_mean = mean_obj[l, e, bd] - mean_obj[l, e, npid[l]]
                inc_ucb = sol.obj[l, e, bd] - sol.obj[l, e, npid[l]]
                gap = max(inc_ucb - inc_mean, 0.0)
                cand.append(dict(layer=l + 1, expert=int(e), rank=int(rank[l, e]),
                                 chosen=f"{u[l, e]}/{d[l, e]}", native=f"{nu[l]}/{nd[l]}",
                                 best_demotion=f"{PU[bd]}/{PD[bd]}", demoted=bool(PU[pid[l, e]] + PD[pid[l, e]] < natb[l]),
                                 measured=bool(dmg.m["measured"][l, e]),
                                 x_work=float(dmg.m["x_work"][l, e]), x_tool=float(dmg.m["x_tool"][l, e]),
                                 inc_mean=float(inc_mean), inc_ucb=float(inc_ucb), margin=float(margin),
                                 priority=float(gap / (margin + 1e-7))))
        cand.sort(key=lambda x: -x["priority"])
        picked = [c for c in cand if not c["measured"]][:top]
        l2 = [c for c in cand if c["layer"] == 2 and not c["measured"]][:8]
        for c in l2:
            if c not in picked:
                picked.append(c)
        per_layer = {}
        for c in picked:
            per_layer.setdefault(c["layer"], []).append(c["expert"])
        weight = {}
        for c in cand:
            if not c["measured"]:
                weight[c["layer"]] = weight.get(c["layer"], 0.0) + c["priority"]
        ranked = sorted(weight, key=lambda k: -weight[k])
        out[str(cap)] = dict(experts=picked, by_layer={str(k): sorted(v) for k, v in sorted(per_layer.items())},
                             layers_by_total_priority=[dict(layer=k, priority=round(weight[k], 3),
                                                            gpu_demoted=sum(1 for c in cand if c["layer"] == k and c["demoted"]))
                                                       for k in ranked[:16]],
                             gpu_demotion_candidates=len(cand))
    jdump(OUT / "margin_spotchecks.json", dict(
        method=("For each GPU-resident expert in residence_dp_3pair: best demotion option vs best option at "
                "or above native bits (or CPU) under the solved prices. priority = (UCB - mean) objective "
                "increment of that demotion / |Lagrangian margin|: large when an unmeasured expert sits near "
                "the decision boundary and its error estimate is uncertain. Measured experts are excluded; "
                "the top 8 L2 candidates are always included."),
        caps=out))
    log("spot checks written")


def stage_report() -> None:
    rows = list(csv.DictReader((OUT / "comparison.csv").open(encoding="utf-8")))
    cols = [("schedule", "schedule"), ("gpu_GiB_max_rank", "GPU GiB/rank"), ("cpu_resident_GiB", "CPU GiB"),
            ("routed_total_GiB", "routed GiB"), ("n_22_gpu", "2/2 on GPU"), ("n_cpu_above_native", "CPU above native"),
            ("fit_work", "work (fit)"), ("fit_tool", "tool (fit)"), ("dev_work", "work (dev)"), ("dev_tool", "tool (dev)"),
            ("tool_cvar90_fit", "tool CVaR90 fit"), ("tool_cvar90_dev", "tool CVaR90 dev"),
            ("C1T9_mean_ms", "C1T9 ms"), ("C2T9_mean_ms", "C2T9 ms"), ("C8T5_mean_ms", "C8T5 ms"),
            ("C8T9_mean_ms", "C8T9 ms"), ("C8T9_p95_ms", "C8T9 p95"), ("L40e155", "L40e155"), ("L10e021", "L10e021")]
    lines = ["# Residence-aware optimizer: full comparison", "",
             "Error indices are predicted gate²-weighted relative error power summed over routed experts, "
             "normalized so HBP 3.25 native = 1.000 (lower is better). `fit` = fit-corpus exposure "
             "(selection data); `dev` = the 38-session agentic dev panel. Tool CVaR90 = mean regression vs "
             "native of the worst 10% of tool sessions, as a fraction of the mean native session error. "
             "Latency = 63-layer mirrored_dyn step mean (C8T9 also p95) on dev batches, AVX-512 "
             "width-invariant decode. Expert columns show u/d and residence (g = GPU, c = CPU).", ""]
    pandora = [r for r in rows if r.get("mode", "pandora_residence") == "pandora_residence"]
    for cap in sorted({r["cap_GiB"] for r in pandora}, key=int):
        lines += [f"## {cap} GiB per GPU", "", "| " + " | ".join(h for _, h in cols) + " |",
                  "|" + "|".join("---" if k in ("schedule", "L40e155", "L10e021") else "---:" for k, _ in cols) + "|"]
        for r in pandora:
            if r["cap_GiB"] == cap:
                lines.append("| " + " | ".join(f"`{r[k]}`" if k == "schedule" else r[k] for k, _ in cols) + " |")
        lines.append("")
    vram = [r for r in rows if r.get("mode") == "pure_vram"]
    if vram:
        vcols = [("budget_bpw", "budget bpw"), ("schedule", "schedule"), ("routed_total_GiB", "routed GiB"),
                 ("routed_MiB_per_token", "MiB/token"), ("n_22", "2/2"), ("n_below_native", "below native"),
                 ("n_above_native", "above native"), ("max_gpu_pairs_per_layer", "max pairs/layer"),
                 ("fit_work", "work (fit)"), ("fit_tool", "tool (fit)"), ("dev_work", "work (dev)"),
                 ("dev_tool", "tool (dev)"), ("tool_cvar90_fit", "tool CVaR90 fit"),
                 ("tool_cvar90_dev", "tool CVaR90 dev"), ("L40e155", "L40e155"), ("L10e021", "L10e021")]
        lines += ["## Pure-VRAM (zero-offload) schedules", "",
                  "Every expert GPU-resident; one total routed trellis budget. Same error table, UCBs, "
                  "single-expert caps and CVaR-90 guard as the EP4+CPU runs; the envelope is the depth bands "
                  "plus the demotions of the existing schedules at that budget, and the guard reference is the "
                  "first listed one (EP4 2.75, cap160, HawkBearPig v2). MiB/token = expected routed trellis "
                  "bytes read per token (8 experts x 63 layers) under the fit 70/30 routing mix, a batch-1 "
                  "decode speed proxy; `_speedmatch` schedules hold it at or below the reference's. Rank "
                  "placement and latency are deployment-specific and omitted.", "",
                  "| " + " | ".join(h for _, h in vcols) + " |",
                  "|" + "|".join("---" if k in ("schedule", "L40e155", "L10e021") else "---:" for k, _ in vcols) + "|"]
        lines += ["| " + " | ".join(f"`{r[k]}`" if k == "schedule" else r[k] for k, _ in vcols) + " |" for r in vram]
        lines.append("")
    fr = OUT / "frontier.csv"
    if fr.exists():
        f_rows = list(csv.DictReader(fr.open(encoding="utf-8")))
        fcols = [("cap_GiB", "cap"), ("latency_budget_vs_cap160", "budget × cap160"), ("fit_work", "work (fit)"),
                 ("fit_tool", "tool (fit)"), ("dev_work", "work (dev)"), ("dev_tool", "tool (dev)"),
                 ("tool_cvar90_fit", "tool CVaR90 fit"), ("tool_cvar90_dev", "tool CVaR90 dev"),
                 ("cpu_resident_GiB", "CPU GiB"), ("C1T9_mean_ms", "C1T9 ms"), ("C8T9_mean_ms", "C8T9 ms")]
        lines += ["## Quality vs latency frontier (3-pair, trust region on)", "",
                  "Latency budget = cap160's fit-side step latency × factor, applied to C1T9, C2T9 and C8T9 means.", "",
                  "| " + " | ".join(h for _, h in fcols) + " |", "|" + "|".join("---:" for _ in fcols) + "|"]
        lines += ["| " + " | ".join(r[k] for k, _ in fcols) + " |" for r in f_rows]
        lines.append("")
    (OUT / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    log("comparison.md written")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["cache", "model", "optimize", "vram", "frontier", "evaluate", "spotchecks",
                                      "report", "all"])
    ap.add_argument("--caps", type=int, nargs="+", default=CAPS)
    ap.add_argument("--budgets", nargs="+", default=list(VRAM_BUDGETS), choices=list(VRAM_BUDGETS),
                    help="pure-VRAM routed budgets (bpw size class) for the vram stage")
    ap.add_argument("--menus", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--robust", action="store_true", help="also price dev-panel exposure for unmeasured experts")
    ap.add_argument("--trust-rho", default=TRUST_RHO,
                    help="'bands' (depth-aware tested envelope, default) or a uniform per-layer fit-share cap")
    ap.add_argument("--no-trust", action="store_true", help="drop the tested-envelope trust region (reference only)")
    ap.add_argument("--no-offload", action="store_true",
                    help="with `optimize`: pure-VRAM mode (every expert on GPU, total budgets from --budgets); "
                         "same as the `vram` stage")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stages = (["cache", "model", "optimize", "vram", "evaluate", "spotchecks", "report"] if a.stage == "all"
              else [a.stage])
    for s in stages:
        t = time.time()
        if s == "cache":
            stage_cache()
        elif s == "model":
            stage_model()
        elif s == "optimize" and a.no_offload:
            stage_vram(a.budgets, a.menus)
        elif s == "optimize":
            trust = None if a.no_trust else ("bands" if a.trust_rho == "bands" else float(a.trust_rho))
            stage_optimize(a.caps, a.menus, a.robust, trust)
        elif s == "vram":
            stage_vram(a.budgets, a.menus)
        elif s == "frontier":
            stage_frontier([c for c in (67, 76) if c in a.caps] or a.caps)
        elif s == "evaluate":
            stage_evaluate(a.caps)
        elif s == "spotchecks":
            stage_spotchecks(a.caps)
        elif s == "report":
            stage_report()
        log(f"stage {s} done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
