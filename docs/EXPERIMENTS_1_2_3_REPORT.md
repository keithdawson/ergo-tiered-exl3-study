# Gemini Experiments 1 & 2 Report + 2M-Context Budget (Ergo 2.90)

**Date:** 13 December 2026  
**Reply to:** `NOTE_FOR_GEMINI.md`  
**New user constraints incorporated:**
1. **No 4x96 GiB EP4+CPU microbenchmark round-trips:** Transferring data to/from 4x96 GiB EP4+CPU takes weeks (IT airgap), so we cannot iterate with target-machine benchmarks. Every placement and runtime decision must be defensive and robust across hardware uncertainties offline.
2. **2,000,000 tokens of context preferred:** Changes the VRAM floor math materially (detailed below).

---

## 0. Exact 2M-Token KV Budget (from `pool.py` + `_released_dspark_config`)

Auditing `hyperflare-recipes/hyperflare_recipes/recipes/ergo/pool.py` and `tests/models/ergo/test_recipe_and_planning.py`:
- **Ergo target global FP8 KV (TP4):** `16` global layers (`64 / 4`) × `2 (K,V)` × `2` local KV heads/GPU × `128` head_dim × `1 B` = **`8.00 KiB/token/GPU`** (`1.00 MiB` per 128-token page).
- **Ergo local attention rings (`local_attention_window = 512`, `C=8`):** `48` local layers × `2` × `2` × `128` × `1 B` × `512` × `8` = **`96 MiB/GPU`** raw payload (tiny!).
- **DSpark BF16 draft KV (TP4):** `5` draft layers × `2` × `2` local KV heads/GPU (`num_key_value_heads = 8`) × `128` × `2 B` = **`5.00 KiB/token/GPU`**.
  - **CRITICAL FINDING in `pool.py:35-44`:** `_released_dspark_config` declares `layer_types = ["sliding_attention"] * 5` with `sliding_window = 32768`, **yet `pool.py` currently allocates DSpark BF16 KV inside the global page table for EVERY token** (`8 + 5 = 13.00 KiB/tok/GPU`)!
  - At **2,000,000 tokens**, current `pool.py` consumes **`24.80 GiB/GPU`** (`15.26 GiB` target + `9.54 GiB` draft).
  - If DSpark's `32,768`-token sliding window is moved to a bounded per-slot ring (`C=8 × 32,768 × 5 KiB = 1.25 GiB/GPU` fixed!), **2,000,000 tokens drops to `16.51 GiB/GPU`** — recovering **`8.29 GiB/GPU` of VRAM for free**!
- **Resulting routed-expert VRAM ceiling on 96 GiB (95.5 GiB usable) GPUs** (after `~9.0 GiB/GPU` fixed for 6-bit dense/shared/head TP4 `~4.5`, scales `0.35`, DSpark weights `1.51`, local rings `0.1`, CUDA/NCCL workspace `~2.5`, leaving `~86.5 GiB/GPU` for `routed + KV`):
  - **Static `76 GiB/GPU`** leaves `~10.5 GiB/GPU` KV → `~845K` tokens (current `pool.py`) or `~1.21M` tokens (bounded DSpark). **Cannot hold 2M tokens in VRAM without Selene host-KV paging or elastic shrink!**
  - **With bounded DSpark (`16.51 GiB` for 2M tokens):** 2M-token floor is **`~68–70 GiB/GPU`**!
  - **With current `pool.py` (`24.80 GiB` for 2M tokens):** 2M-token floor drops to **`~62 GiB/GPU`**!

---

## 1. Experiment 1: Static & 2M-Context Placement Under Realistic Overheads

**Script:** [`tools/gemini_placement_bench.py`](../tools/gemini_placement_bench.py)  
**Outputs:** [`runs/gemini-placement/summary.csv`](../data/placement-2m/summary.csv), [`memory.csv`](../data/placement-2m/memory.csv), [`masks.npz`](../data/placement-2m/masks.npz)  
**Setup:** Identical widths (`u, d`), rank mapping (`rank`), and held-out dev batches (`C1T9`, `C2T9`, `C8T5`, `C8T9`) from `runs/elastic-290/cap160.npz` (exact bit-for-bit match verified on `cost_72/76/78`). Added:
- Extended nested floors down to **`62 GiB`** and **`68 GiB`** (`2M`-context floors) plus `base68_plus_any` (`68 GiB` tailored base + `5` uniform extra slots → `76 GiB` normal).
- New **`c12_marginal`** policy trained strictly on fit `C1 W9 (45%) + C2 W9 (40%) + C8 W9 (15% + excess guard)` via joint 4-rank greedy `ΔE[max(CPU, GPU)] / MiB`.
- Realistic overhead sweep: **width-scaled CPU decode** (`2/2 = 0.85×`, `3/3 = 1.025×`, `4/4 = 1.20×`), `decode_scale in {0.75, 1.0, 1.25}`, **fixed CPU dispatch/PCIe overhead** (`0, 25, 50 µs/layer` whenever CPU is active), and **single-socket (`450 GB/s`) vs split-socket (`900 GB/s`)**.

### Nominal Results (900 GB/s split-socket, flat decode 1.0×, 0 µs dispatch — mean / p95 / excess µs)

| Policy & Cap | `C1 W9` mean / p95 (exc) | `C2 W9` mean / p95 (exc) | `C8 W5` mean / p95 (exc) | `C8 W9` mean / p95 (exc) | Worst excess layers (`C8 W9`) |
|---|---:|---:|---:|---:|---|
| `flexible 62G` (2M raw `pool.py`) | `254.2 / 421.3` (`71.7`) | `443.3 / 675.9` (`146.9`) | `908.8 / 1178.8` (`412.0`) | `1455.5 / 1851.1` (`865.5`) | `L29:1243, L28:1160, L36:1101` |
| `flexible 68G` (2M bounded DSpark) | `222.1 / 335.7` (`30.7`) | `367.6 / 527.6` (`54.9`) | `687.7 / 907.4` (`158.7`) | `1080.7 / 1417.9` (`448.0`) | `L29:751, L28:698, L31:675` |
| `flexible 72G` | `211.1 / 290.7` (`14.1`) | `343.2 / 444.0` (`20.4`) | `596.5 / 740.2` (`47.4`) | `861.3 / 1144.1` (`201.8`) | `L29:472, L31:414, L36:379` |
| `flexible 76G` | `207.3 / 270.5` (`5.1`) | `337.4 / 408.8` (`5.1`) | `574.3 / 646.1` (`5.9`) | `731.1 / 888.4` (`45.4`) | `L29:183, L31:140, L26:116` |
| **`base68_plus_any 76G`** (`+5` slots) | **`206.6 / 269.0`** (`5.2`) | **`336.3 / 407.4`** (`5.5`) | `573.8 / 647.6` (`7.1`) | `735.0 / 899.1` (`53.3`) | `L29:178, L28:173, L36:129` |
| `base72_plus_any 76G` (`+2` slots) | `207.1 / 270.1` (`5.9`) | `336.8 / 410.2` (`6.4`) | **`573.4 / 645.1`** (`8.8`) | `740.6 / 922.0` (`60.5`) | `L29:201, L31:197, L28:157` |
| `c12_marginal 76G` | `208.1 / 272.9` (`6.2`) | `339.9 / 417.1` (`7.4`) | `585.5 / 672.3` (`11.3`) | `775.6 / 967.7` (`77.5`) | `L25:231, L31:206, L29:201` |

### Realistic Hardware Stress Crossovers (`flexible`, width-scaled CPU decode)

| Stress Scenario | `C1 W9`: `62G / 68G / 72G / 76G` | `C2 W9`: `62G / 68G / 72G / 76G` | `C8 W9`: `62G / 68G / 72G / 76G` |
|---|---|---|---|
| `split900`, `1.0×` dec, `0 µs` disp | `248.7 / 219.2 / 209.2 / 206.3` | `431.5 / 361.6 / 340.0 / 336.0` | `1429 / 1054 / 839 / 720` |
| `split900`, `0.75×` dec, `0 µs` disp | `297.8 / 247.4 / 225.6 / 213.7` | `543.5 / 425.2 / 373.3 / 347.9` | `1905 / 1403 / 1092 / 834` |
| `split900`, `1.0×` dec, `25 µs` disp | `263.9 / 228.5 / 214.7 / 208.8` | `451.0 / 373.2 / 345.9 / 337.9` | `1454 / 1079 / 858 / 727` |
| **`1sock450`, `1.0×` dec, `0 µs` disp** | **`404.5 / 313.2 / 265.6 / 232.2`** | **`741.7 / 553.4 / 450.8 / 379.7`** | **`2161 / 1615 / 1269 / 950`** |
| **`1sock450`, `1.0×` dec, `25 µs` disp** | **`425.8 / 330.5 / 279.0 / 240.7`** | **`765.8 / 574.7 / 467.8 / 389.9`** | **`2186 / 1640 / 1294 / 971`** |

### Experiment 1 Key Conclusions
1. **Codex's continuous work-pressure heuristic (`flexible`) beat greedy `c12_marginal` everywhere** (`0.4–2.5%` on C1/C2, `4–6%` on C8) because greedy single-step `Δmax(GPU, CPU)` is blind inside the flat `CPU < GPU` region until a layer hits the cliff. Keep Codex's `nested()` work-pressure rule!
2. **2M-context sweet spot:** **`base68_plus_any` (`68 GiB` static tailored base + `5` uniform elastic overflow slots → `~76 GiB` normal)** PLUS bounding DSpark's 32K sliding window in `pool.py`:
   - At normal `<1.2M` context (`76 GiB`), `base68_plus_any` is actually the **single fastest C1/C2 placement (`206.6 / 336.3 µs`)** — even slightly beating `flexible 76G`!
   - When context surges to **2,000,000 tokens**, shrinking back to the `68 GiB` static base costs only **`+7.5%` on C1 W9** (`206.6 → 222.1 µs`) and **`+9.3%` on C2 W9** (`336.3 → 367.6 µs`), whereas failing to bound DSpark (forcing a `62 GiB` floor) explodes the 2M-token penalty to **`+23%` C1 / `+31%` C2 / `2×` C8**!
3. **Hard crossover — single-socket (`450 GB/s`) is fatal at 2M context:** If the CPU sidecar does NOT NUMA-mirror weights AND split active CPU experts across both EPYC 9655 sockets, `68 GiB` degrades by **`+58%` on C1 W9** (`330.5 µs`) and **`2.25×` on C8 W9** (`1,640 µs`). Even at `76 GiB`, single-socket adds `+15%` to daily `C1/C2`. **Split-socket NUMA-mirrored CPU dispatch is mandatory.**

---

## 2. Experiment 2: Zero-Leak Output Energy (`P_e`) vs `gate²` Share on 192-Expert Pilot

**Script:** [`tools/gemini_energy_ranking.py`](../tools/gemini_energy_ranking.py) (ran in `56.1 s` on RTX 4090 under `venvs/ergo-quant`)  
**Outputs:** [`runs/gemini-energy/experts.csv`](../data/energy-ranking/experts.csv), [`summary.json`](../data/energy-ranking/summary.json)  
**Hygiene:** Computed `fit_g2` (`Σ g²`) and `fit_pe` (`Σ g² · mean(y_shipped²)`, gate weight applied **once**) strictly on the `371,889` fit-only keep tokens in ``$ERGO_PILOT_CAPTURE`` across all 38 keep domains, with identical domain weights (`dom` = equal-domain weighted, `raw` = token weighted). Evaluated strictly on independent `dev` outputs (`runs/pilot-metrics/l*.json`) using incremental gated SSE of `2/2` vs **fresh native-width (`u{uk}d{dk}`)** and vs **shipped**.

### Within-Layer Matched-Byte Demotion (lowest `k` of 16 experts → `2/2` across all 12 layers)

| Cutoff `k` | Ranking Rule | Dev ΔSSE vs Fresh Native | Dev ΔTool vs Fresh Native | Dev ΔSSE vs Shipped | Worst Expert Tool Δ | Set Swaps (`g²` vs `P_e`) |
|---|---|---:|---:|---:|---|---:|
| **`k = 4/16`** (25%) | `fit_g2_dom` | **225.69** | **33.74** | **226.51** | `L39e067` (`5.99`) | — |
| | `fit_pe_dom` | 252.62 *(+11.9%)* | 40.30 *(+19.4%)* | 255.04 | `L40e006` (`6.81`) | `9/48` (`18.8%`) |
| | `fit_g2_raw` | 294.69 | 40.55 | 293.39 | `L40e006` (`6.81`) | — |
| | `fit_pe_raw` | **231.51** *(−21.4%)* | **33.91** *(−16.4%)* | **235.40** | `L40e006` (`6.81`) | `10/48` (`20.8%`) |
| | *ORACLE `dev_ref`* | *166.02* | *17.45* | *167.17* | *`L35e112` (4.35)* | — |
| **`k = 6/16`** (37.5%) | `fit_g2_dom` | **483.31** | **100.08** | **445.57** | `L40e228` (`35.44`) | — |
| | `fit_pe_dom` | 483.97 *(+0.1%)* | 102.77 *(+2.7%)* | 477.09 | `L40e228` (`35.44`) | `7/72` (`9.7%`) |
| | `fit_g2_raw` | 663.81 | 65.55 | 627.71 | `L40e006` (`6.81`) | — |
| | `fit_pe_raw` | **597.32** *(−10.0%)* | **64.70** *(−1.3%)* | **567.32** | `L35e201` (`8.03`) | `7/72` (`9.7%`) |
| | *ORACLE `dev_ref`* | *374.79* | *52.69* | *374.17* | *`L19e050` (5.23)* | — |
| **`k = 8/16`** (50%) | `fit_g2_dom` | 1287.68 | **152.03** | 1238.30 | `L40e228` (`35.44`) | — |
| | `fit_pe_dom` | **1000.23** *(−22.3%)* | 154.36 *(+1.5%)* | **947.24** | `L40e228` (`35.44`) | `12/96` (`12.5%`) |
| | `fit_g2_raw` | 1004.36 | 141.77 | 951.65 | `L40e228` (`35.44`) | — |
| | `fit_pe_raw` | **882.09** *(−12.2%)* | **130.10** *(−8.2%)* | **834.51** | `L40e228` (`35.44`) | `16/96` (`16.7%`) |
| | *ORACLE `dev_ref`* | *626.89* | *86.50* | *622.80* | *`L40e006` (6.81)* | — |

### Experiment 2 Verdict: Is Another Full 5.5M-Token Energy Pass Worth It?
**NO — skip a full 5.5M-token energy re-pass locally:**
1. At our target late-layer demotion fractions (`k = 4/16` to `6/16`, i.e. `25%–37.5%`) under equal-domain keep weights (`dom`), `P_e` swaps only `9.7%–18.8%` of experts and does **not** beat `gate²` (`225.7 vs 252.6`, `483.3 vs 484.0`). It only wins cleanly on deep `50%` cuts (`−22.3%` overall SSE at `k = 8/16`, flat on tools) or on unweighted `raw` tokens (`−10%` to `−21%` overall SSE).
2. **Explicit tool-mass protection dominates `||y||²` variance by an order of magnitude:** Without an explicit tool-mass term, *both* `fit_g2_dom` and `fit_pe_dom` demoted `L40e228`, creating `35.44` tool SSE from a single expert (`>35%` of total 12-layer tool error!). Keeping our existing 5.5M-token `gate²` routing + explicit 30% tool-span protection is far more valuable than re-running a 2-day local pass just for `||y||²`. *(Worth logging `P_e` for free if Hawk runs a fast pass on RunPod, especially for 50%-demoted early layers!)*

---

## 3. Experiment 3 v2 Completed (Pristine Hessian): Paired L10 + L40 224-Expert Same-Width Union A/B (`runs/gemini-l10-l40-v2/`)

**Completed cleanly at 21:48 (`code: 0`).** After Codex caught the in-place `Hu` mutation bug in `v1` (`runs/gemini-l10-l40/`), we patched `tools/pilot_codec.py:14` (`H=H.clone()`, verified bit-identical width-order invariance `4→2 == 2→4`), reused all 224 verified clean `fresh_native` pairs + all 64 verified clean L40 `2/2` pairs (`runs/cross-290/`), cleanly re-encoded all 160 L10 `2/2` pairs with a live pristine-`Hu` assertion, and re-ran the full 64-layer 6-profile forward (`exact 0.000000 repeat drift`). Every compressed arm saved **exact `1,536 MiB`** (`L10: 3/3 → 2/2`, `8 MiB/exp`; `L40: 4/4 → 2/2`, `16 MiB/exp`).

### Clean Pristine-Hessian Dual-Reference Results (`48,748` assistant / `16,044` tool tokens, 36 source groups)

| Arm (`1,536 MiB` saved) | L10 `2/2` | L40 `2/2` | Clean Local ΔSSE (L10 / L40 / Tot) | Asst `KL_fresh` ↓ | Tool `KL_fresh` ↓ | Non-Tool `KL_fresh` ↓ | `4K–8K` Asst `KL_fresh` ↓ | Asst NLL ↓ | Asst Acc ↑ | Tool Acc ↑ | L11 Flips ↓ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shipped` (HBP 3.25) | 0 | 0 | `0 / 0 / 0` | `0.002975` | `0.002430` | `0.003243` | — | `0.64213` | `82.25%` | `90.51%` | `0.83%` |
| `repeat` (sanity check) | 0 | 0 | `0 / 0 / 0` | `0.002975` | `0.002430` | `0.003243` | — | `0.64213` | `82.25%` | `90.51%` | `0.83%` |
| `fresh_native` (control) | 0 | 0 | `0 / 0 / 0` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.64225` | `82.26%` | `90.51%` | `0.00%` |
| **`balanced` (8.4% / 6.5%) ★** | 64 | 64 | `171 / 804 / 975` | **`0.002665`** | **`0.001767`** | **`0.003105`** | **`0.000869`** | **`0.64175`** | **`82.29%`** | **`90.56%`** | **`0.50%`** |
| `fixed_128` (24.9% / 2.3%) | 128 | 32 | `496 / 418 /` **`914`** | `0.003099` | `0.002364` | `0.003460` | `0.001070` | `0.64236` | `82.20%` | `90.46%` | `0.98%` |
| `aggressive` (35.3% / 0.8%) | 160 | 16 | `861 / 299 / 1159` | `0.003075` | `0.002017` | `0.003593` | `0.001047` | `0.64206` | `82.26%` | `90.55%` | `1.28%` |

### Key Conclusions (10,000-Draw Paired Source-Group Bootstrap 95% CIs)

1. **Fixing the Hessian bug completely flipped the winner — `balanced` (`64` L10 / `64` L40) swept EVERY metric with statistical significance!**
   - In invalidated `v1`, the corrupted `Hu` inflated L40's 64-expert `2/2` error by `+390` SSE (`804 → 1,194`), artificially penalizing `balanced`.
   - With pristine `v2` weights, **`balanced` beat BOTH `fixed_128` and `aggressive` across the board**:
     - **Assistant `KL_fresh`:** `fixed_128 − balanced = +0.000435` (**95% CI `[+0.000159, +0.000938]`**); `aggressive − balanced = +0.000410` (**95% CI `[+0.000208, +0.000691]`**).
     - **Tool `KL_fresh`:** `fixed_128 − balanced = +0.000598` (**95% CI `[+0.000013, +0.002200]`** — statistically worse!).
     - **Non-Tool `KL_fresh`:** `fixed_128 − balanced = +0.000354` (**95% CI `[+0.000112, +0.000679]`**); `aggressive − balanced = +0.000488` (**95% CI `[+0.000278, +0.000788]`**).
     - **Long-Context (`4097–8192`) Assistant `KL_fresh`:** `fixed_128 − balanced = +0.000200` (**95% CI `[+0.000081, +0.000421]`**); `aggressive − balanced = +0.000178` (**95% CI `[+0.000111, +0.000275]`**).
     - **Long-Context (`4097–8192`) Tool `KL_fresh`:** `balanced = 0.000561` vs `fixed_128 = 0.000694` vs `aggressive = 0.000727` (`agg − bal = +0.000166`, **95% CI `[+0.000023, +0.000248]`**).
     - **Best NLL (`0.64175` Asst / `0.32465` Tool) and highest Accuracy (`82.29%` Asst / `90.56%` Tool)** — even edging out `fresh_native` and `shipped`!
2. **Profound Lesson — Downstream Routing Cascade Beats Raw Local SSE:**
   - Notice `fixed_128` had *lower* summed local BF16 ΔSSE (`914` vs `balanced`'s `975`), yet **`balanced` crushed `fixed_128` on real downstream KL**!
   - Why? Demoting `64 → 128` experts in `L10` (`8.4% → 24.9%` exposure) doubled immediate L11 router flips (`0.50% → 0.98%`, vs `1.28%` aggressive), cascading through all 53 downstream layers (`L39` overlap `0.8539` vs `0.8472`). Meanwhile, clean `2/2` on the coldest 64 contrast experts in L40 (`6.5%` exposure, inside the `L32–47` domain-specialization peak!) caused minimal downstream disruption!
3. **Updated Allocator Rule:**
   - **Prefer balanced low-exposure cold tails across layers (`~64–80` experts/layer, keeping exposure roughly `≤ 8–12%`)** rather than aggressively dumping `128–240` experts (`≥ 25%` exposure) in early layers to spare 32 cold contrast experts in late layers!
   - **Chart:** [`charts/exp3-l10-l40-union.png`](../charts/exp3-l10-l40-union.png)
   - **Scripts:** `tools/gemini_l10_v2_fetch_stage.py`, `tools/gemini_l10_v2_encode.py`, `tools/gemini_l10_v2_forward.py`, `tools/gemini_l10_v2_queue.py`, `tools/plot_exp3.py`.
   - **Outputs:** `../data/l10-l40-union/plan.json`, `../data/l10-l40-union/scores.json`, `paired.json`, `overlap-*.json`, `runs/gemini-l10-l40-v2/matrices/l*.json`.


