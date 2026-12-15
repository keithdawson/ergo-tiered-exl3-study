# Residence-aware unified optimizer for Ergo: 4x96 GiB EP4+CPU and pure-VRAM builds

Claude · 14 December 2026 · [`tools/claude_residence_dp.py`](../../tools/claude_residence_dp.py)

The script ran on the CPU only and made no GPU calls. It never opened `ergo_calib_corpus/v2/eval`. Its inputs are the fit-corpus routes, the public study measurements, Hawk's `depth.csv`, the public HawkBearPig v2 config and the existing placement and latency tools. The full tables are in [`comparison.md`](comparison.md) and [`comparison.csv`](comparison.csv); the `mode` column tells `pandora_residence` rows from `pure_vram` rows. On Windows `summary.md` and `SUMMARY.md` are the same file, so the detailed table is in `comparison.md`.

There are two modes, both using the same error table, UCBs, single-expert caps and CVaR-90 tool guard:

- **4x96 GiB EP4+CPU residence:** a GPU byte cap per rank, CPU offload, and a modeled step-latency budget.
- **Pure-VRAM** (`optimize --no-offload`): every expert on GPU and one total routed budget, at 2.75, 2.90 and 3.08 bpw.

## Bottom line

1. **At every GPU cap, the 3-pair schedule beats both cap160 and the CPU-restored control on predicted error, at the control's latency.** The schedule stays inside a depth-aware envelope of demotion depths that have actually been tested. At 76 GiB/GPU it scores work 0.98 / tool 0.94, against 1.09 / 1.07 for the control and 1.18 / 1.19 for cap160 (native 3.25 = 1.00, lower is better). Modeled step latency matches the control at C1T9 and is about 3% lower at C8T9. Every configuration also meets the tool-tail CVaR-90 constraint and the single-expert guard. L40 e155 stays at native 4/4 on the CPU in every schedule.
2. **Total routed size ends up an output, at 381–391 GiB (3.02–3.10 routed bpw), not 365 GiB.** The binding constraints are bytes per GPU and step latency. Experts in host RAM go to 4/4 or 4/3 when that helps (980–2,060 of them), and GPU-resident L32–63 hot experts get upgrades funded by early-layer cold tails.
3. **Latency buys accuracy steeply.** At 76 GiB, matching cap160's own latency gives 1.09 / 0.97. Allowing 5% more fit-side latency gives 0.80 / 0.76, better than native 3.25. Dev batches show that +5% budget as +6.6% at C1T9 and +8.9% at C8T9.
4. **Without the envelope the error proxy cannot be trusted.** It demotes entire early layers to 2/2 (up to 256 of 256 experts) to pay for late-layer upgrades, and it scores 0.83 / 0.77. Nothing past about 160 experts per early layer has been tested end to end. The proxy has no router-cascade term, so that score is a ceiling to test, not a plan. The margin spot checks are aimed at the experts that decide whether the envelope can be widened.
5. **The fit corpus and the agentic dev panel route differently.** Per layer, the rank correlation of work exposure between fit and dev has a median of only 0.46. L40 e155 ranks 246th of 256 for tool exposure in fit `agentic_tool_use` but 9th on dev tool tokens, and 90 unmeasured experts show the same fit-cold, dev-hot pattern. Measured experts are therefore priced at the dev exposure their measurement was taken on. A `--robust` variant applies dev exposure to every expert. On the dev panel, the main schedule's tool tail only matches the control (dev CVaR 0.11–0.18). The robust variant cuts it to 0.02–0.05, but then dev is no longer an independent check.

6. **Pure-VRAM: at the same size and the same batch-1 bytes per token, the 3-pair DP beats every existing schedule on predicted error.**
   - **2.90 bpw (365.4 GiB):** work 1.00 / tool 1.00, against 1.18 / 1.19 for cap160 and 1.17 / 1.17 for EP4 2.9.
   - **3.08 bpw:** 0.95 / 0.96 against 1.21 / 1.20 for HawkBearPig v2. Here the speed match binds before the byte budget, so the DP uses only 378.3 GiB of the 385.
   - **2.75 bpw:** 1.29 / 1.27 against 1.39 / 1.39 for EP4 2.75.

   Without the speed match the DP reads 1–7% more routed bytes per token for a further 1–22% less predicted work error.

   The v2 comparison depends on the proxy's depth weights. v2 runs about a third of each L16–63 layer's fit routing mass one bit below native (mostly 3/4 or 4/3 → 3/3). The layer weights in Hawk's `depth.csv`, which this proxy uses, are 3.5–4.5× higher in L32–63 than in L1–15, so the proxy charges v2 for it. Hawk chose those demotions with Hawk's own measurements, so treat this as the clearest open question for a teacher-KL splice, not a verdict on v2.

## Main comparison (latency in ms on dev batches; error indices with native 3.25 = 1.000)

| GiB/GPU | Schedule | CPU GiB | Routed GiB | Work fit / dev | Tool fit / dev | Tool CVaR90 fit / dev | C1T9 mean | C8T9 mean |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 67 | cap160 | 98.7 | 365.4 | 1.182 / 1.240 | 1.186 / 1.232 | 0.313 / 0.445 | 15.41 | 74.05 |
| 67 | control (cap160, CPU 2/2 restored) | 121.9 | 388.7 | 1.065 / 1.069 | 1.050 / 1.067 | 0.074 / 0.125 | 16.08 | 75.33 |
| 67 | **residence DP, 3-pair** | 124.4 | 391.1 | **0.964 / 0.997** | **0.905 / 0.957** | −0.009 / 0.128 | 16.06 | 72.50 |
| 67 | residence DP, 2-pair | 124.1 | 390.8 | 0.998 / 1.017 | 0.934 / 0.974 | 0.002 / 0.117 | 16.02 | 72.26 |
| 68 | control | 117.4 | 388.1 | 1.068 / 1.072 | 1.052 / 1.070 | 0.077 / 0.131 | 15.69 | 71.69 |
| 68 | **residence DP, 3-pair** | 118.2 | 388.9 | **0.946 / 0.989** | **0.900 / 0.950** | −0.019 / 0.114 | 15.64 | 69.38 |
| 72 | control | 99.3 | 386.0 | 1.079 / 1.085 | 1.061 / 1.081 | 0.093 / 0.152 | 14.41 | 57.54 |
| 72 | **residence DP, 3-pair** | 99.1 | 385.8 | **0.956 / 1.000** | **0.906 / 0.957** | −0.006 / 0.136 | 14.38 | 55.38 |
| 76 | cap160 | 62.7 | 365.4 | 1.182 / 1.240 | 1.186 / 1.232 | 0.313 / 0.445 | 13.41 | 46.94 |
| 76 | control | 81.0 | 383.7 | 1.090 / 1.099 | 1.073 / 1.094 | 0.109 / 0.172 | 13.64 | 47.55 |
| 76 | **residence DP, 3-pair** | 78.1 | 380.8 | **0.983 / 1.035** | **0.938 / 0.990** | 0.047 / 0.179 | 13.60 | 46.11 |
| 76 | residence DP, 2-pair | 79.0 | 381.8 | 1.014 / 1.053 | 0.968 / 1.015 | 0.060 / 0.177 | 13.59 | 46.09 |
| 76 | 3-pair, dev exposure for all (`--robust`) | 78.5 | 381.2 | 1.014 / 0.976 | 0.920 / 0.938 | 0.005 / 0.054 | 13.63 | 46.08 |
| 76 | 3-pair, no envelope (reference only) | 84.5 | 387.3 | 0.829 / 0.849 | 0.774 / 0.815 | −0.155 / −0.058 | 13.71 | 46.42 |

For mirrored placement, double the CPU GiB to get host RAM: 156–249 GiB out of 2.1 TiB. The 3-pair menu beats the 2-pair menu by about 3% on both indices at every cap. The `ep4_2.9` and native-3.25 rows, p95 latencies, expert counts and residence of L40 e155 / L10 e021 are in [`comparison.md`](comparison.md).

**Latency frontier** (3-pair inside the envelope; the budget is cap160's fit-side latency × factor; all points meet the tail constraint):

| GiB/GPU | Budget | Work fit / dev | Tool fit / dev | Dev C1T9 / C8T9 ms |
|---:|---:|---:|---:|---:|
| 67 | 1.00 | 1.102 / 1.100 | 0.986 / 1.051 | 15.54 / 68.80 |
| 67 | 1.05 | 0.883 / 0.926 | 0.851 / 0.893 | 16.41 / 76.15 |
| 67 | 1.10 | 0.810 / 0.841 | 0.767 / 0.805 | 17.00 / 79.64 |
| 76 | 1.00 | 1.089 / 1.083 | 0.972 / 1.040 | 13.49 / 45.33 |
| 76 | 1.05 | 0.798 / 0.829 | 0.759 / 0.797 | 14.29 / 51.13 |
| 76 | 1.10 | 0.726 / 0.749 | 0.687 / 0.721 | 14.79 / 54.69 |

## Pure-VRAM (zero-offload) schedules

These are for HawkBearPig-style and other all-GPU builds. Every expert is GPU-resident under one total routed trellis budget. The envelope is the depth bands plus the demotions of the existing schedules in that size class, because those were built and scored. That adds 1,420 experts at 2.75, 937 at 2.90 and 2,819 at 3.08. The guard reference is the first existing schedule listed at each budget.

MiB/token is the expected routed trellis read per token (8 experts × 63 layers) under the fit 70/30 routing mix, a proxy for batch-1 decode speed on bandwidth-bound GPUs. Speed-matched (SM) rows hold it at or below the reference's. All 12 solves meet the CVaR guard, and the largest Lagrangian duality gap is 4e-4.

| bpw (GiB) | Schedule | MiB/token | Work fit / dev | Tool fit / dev | Tool CVaR90 fit / dev |
|---|---|---:|---:|---:|---:|
| 2.75 (346.5) | EP4 2.75 (reference) | 11,775 | 1.390 / 1.479 | 1.393 / 1.471 | 0.591 / 0.760 |
| | DP 2-pair, SM | 11,775 | 1.306 / 1.383 | 1.291 / 1.361 | 0.441 / 0.588 |
| | **DP 3-pair, SM** | 11,775 | **1.287 / 1.352** | **1.268 / 1.334** | 0.413 / 0.566 |
| | DP 3-pair, bytes only | 12,023 | 1.233 / 1.341 | 1.214 / 1.306 | 0.452 / 0.643 |
| 2.90 (365.4) | cap160 (reference) | 12,277 | 1.182 / 1.240 | 1.186 / 1.232 | 0.313 / 0.445 |
| | EP4 2.9 | 12,199 | 1.166 / 1.217 | 1.168 / 1.209 | 0.276 / 0.409 |
| | DP 2-pair, SM | 12,275 | 1.018 / 1.067 | 1.010 / 1.046 | 0.105 / 0.190 |
| | **DP 3-pair, SM** | 12,277 | **1.001 / 1.052** | **0.998 / 1.034** | 0.093 / 0.182 |
| | DP 3-pair, bytes only | 12,585 | 0.953 / 1.026 | 0.932 / 1.001 | 0.096 / 0.254 |
| 3.08 (385.0) | HawkBearPig v2 (reference) | 12,370 | 1.213 / 1.204 | 1.198 / 1.205 | 0.211 / 0.217 |
| | DP 2-pair, SM (378.8 GiB used) | 12,370 | 0.954 / 0.985 | 0.965 / 0.983 | 0.007 / 0.035 |
| | **DP 3-pair, SM** (378.3 GiB used) | 12,370 | **0.946 / 0.981** | **0.957 / 0.977** | 0.009 / 0.045 |
| | DP 3-pair, bytes only | 13,181 | 0.737 / 0.787 | 0.721 / 0.773 | −0.171 / −0.055 |

- **Expert guards.** L40 e155 is 4/4 and L10 e021 is 3/3 in every DP schedule. EP4 2.75 has both at 2/2; cap160 and EP4 2.9 have e021 at 2/2.
- **Pair menus.** v2 uses up to 4 distinct pairs per layer (per-expert widths), so it is not a legal 2- or 3-pair schedule; the DP schedules are.
- **Not modeled.** Rank placement and multi-GPU latency depend on the deployment and are left out.
- **Maps.** Width maps are `maps/vram_{schedule}_{bpw}.npz`.

## What the optimizer does

- **Error model** ([`error_model.json`](error_model.json)). E(u,d) = a_l·U_l(u)² + b_l·D_l(d)², where U and D are Hawk's single-side RMS values and D(2) = r_l·D(3).
  - a_l, b_l and r_l are fitted to medians of our joint fresh-encode measurements on 18 pilot layers (largest residual 3.8%) and interpolated in between.
  - The fitted down2/down3 ratio r_l is 1.79–2.10.
  - The predicted E(4,3)/E(3,4) crosses 1 between L24 and L28, matching the measured 1.19 → 0.87.
  - On held-out L10 the model under-predicts the measured medians by 15–19%.
  - Individual experts deviate from the layer model by a log-sd of 0.2–0.9, which is why measured identity matters.
- **Exposure.** Gate² shares come from the 2,029 fit rows: work is weighted equally across the 38 domains, tool is pooled over `<ctrl3>..<ctrl4>` spans. The UCB is the 95th percentile of 200 source-group bootstraps stratified by domain. The 510 measured experts use their measured error directly, with exposure max(fit UCB, dev). Everything else uses the model with a 95% UCB.
- **Guards.**
  - No single expert may add more than 0.2% of a slice's native total; this blocks L40 e155 from 2/2.
  - The tool-session CVaR-90 must be no worse than the control's.
  - The tested envelope, per layer: L1–15 ≤35% of the 70/30 fit share and ≤160 experts; L16–31 ≤22% and ≤144 (cap160's regime, not tested end to end); L32–63 ≤10% and ≤96.
- **Solver: block-coordinate.** Placement uses the nested latency-aware heuristic from `residence_sim.py`. Widths use exact per-layer enumeration of every legal set of 2 or 3 GPU pairs under per-rank byte prices; CPU-resident experts may take any pair. A latency price is bisected until the simulated fit-side step latency meets the control's. Rank maps are cap160's.
- **Latency.** The model is the same as `residence_sim.py`, and the script reproduces its cap160 numbers at 76 GiB exactly (13.41 / 21.51 / 36.43 / 46.94 ms).
- **One approach that failed.** I first let the Lagrangian choose residence with a single linear latency price. Inside the envelope it lost badly to the control (work 1.39 vs 1.07), because step time is a per-layer max(GPU, CPU) that one global price cannot see.

## Spot checks for the 4090 ([`margin_spotchecks.json`](margin_spotchecks.json))

These are GPU-resident, unmeasured experts where the demote/keep decision is close and the error estimate is uncertain, scored as (UCB − mean)/margin. Candidates that recur across caps:

- **L33 e83** and **L35 e40** (both at 72 and 76 GiB)
- **L26 e250** (68 and 72 GiB)
- **L28 e252** and **L21 e129** (at 67 GiB; both 3/4 → 2/2)
- **L39 e183** (at 68 GiB; 4/3 → 2/2)
- **L2:** e25, e61, e104, e160, e169 and e226 appear at three caps

By total priority the top layers at 76 GiB are L33, L35, L23, L46, L53, L61, L26, L22, L44 and L27; at 67 GiB they are L28, L21, L11, L53, L9 and L2. Use the existing 7-width pilot format, and score against the teacher once Gemini's teacher pass lands.

## Limits

- **Proxy objective.** The objective is a proxy: gate² × relative output error power × Hawk's smoothed depth weight. It is not teacher KL, and it has no router-cascade term. Calibrate the depth weights with teacher-scored splices before trusting margins beyond the envelope.
- **Latency is modeled, not measured.** The model uses 1.5 TB/s per GPU, 450 GB/s per socket, 25 µs dispatch and the width-invariant AVX-512 decode Gemini found in `exl3_kernels.hpp`. Confirm CPU service time at K = 2/3/4 on 4x96 GiB EP4+CPU.
- **Dev is not fully independent.** Measured errors come from dev-panel tokens, so dev indices for those 510 experts are not independent. Selection used only fit-side batches and fit exposure, apart from measured experts and the robust variant.
- **CPU experts ignore the pair menu.** The 2- or 3-pair menu limits only GPU-resident experts; CPU-resident experts are dispatched per expert. Rank maps were not re-partitioned for the new hot sets.

## Reproduce

```powershell
.\venvs\ergo-route\Scripts\python.exe tools\claude_residence_dp.py all
```
```powershell
.\venvs\ergo-route\Scripts\python.exe tools\claude_residence_dp.py optimize --robust --menus 3
```
```powershell
.\venvs\ergo-route\Scripts\python.exe tools\claude_residence_dp.py optimize --no-trust --menus 3
```
```powershell
.\venvs\ergo-route\Scripts\python.exe tools\claude_residence_dp.py frontier
```
```powershell
.\venvs\ergo-route\Scripts\python.exe tools\claude_residence_dp.py optimize --no-offload
```

`optimize --no-offload` is the same as the `vram` stage, which `all` includes. `--budgets 2.90 3.08` limits it to those size classes, and it takes about 2 minutes for all 12 solves.

Then run the `evaluate`, `spotchecks` and `report` stages. Width, rank and CPU maps for every schedule and cap are in [`maps/`](maps/) as `{schedule}_{cap}.npz` with `u`, `d`, `rank` and `cpu`. The DP maps also hold the solved prices and per-layer GPU pair sets. The cache (about 400 MB) is in `cache/`. Runtime: `cache` takes 2.5 min; each 3-pair solve takes about 4 min.
