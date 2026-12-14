# Overnight GPU Experiments Report (L40 Equal-Byte Bit-Swap, 5-Layer Early Cascade, & 6-Layer Mid/Late BF16 Survey)

**Date:** 14 December 2026  
**Hardware:** Single RTX 4090 (24 GB VRAM), `exllamav3` 1.6.8 (`mul1`), pristine `H.clone()` with live `torch.equal(H, H_snap)` invariance checks on every encode stage, CPU-staged per-profile forward swaps, and exact `0.000000` repeat drift across both forward experiments. Total runtime: **6h 08m** (`368.4 min`) sequentially across all three jobs.

---

## Executive Summary — Three Decisive Findings

1. **Job 1 (`data/overnight-l40-bitswap/`) — *Corrected Framing (Shared-Tensor Artifact Removed)*: True BF16 RMS and unbiased `KL_ship` show a mild `−3.5%` to `−6.5%` advantage for `three_bucket_64`, while `two_bucket_128` hurts (`+21%` BF16 MSE, `+19%` `4K–8K` `KL_ship*`).**
   - **Important methodological correction (caught in Round-2 review):** Our initial headline (`−20.4%` Asst `KL_fresh`) was largely a **shared-tensor reference artifact** — `three_bucket_64` and `two_bucket_128` reuse the exact byte-identical `4/4` tensors that make up the `fresh_44` reference (`59%–82%` of L40 traffic contributes `0.0` divergence by construction, worth ~12%–17% of `uniform_33`'s `KL_fresh`!).
   - **Unbiased picture (vs shipped HBP 3.25 `4/4`, which shares ZERO tensors with any arm, AND vs true BF16 local RMS):**
     - **`three_bucket_64` (`64×2/2 + 128×3/3 + 64×4/4`)** is the **only** arm that improves over `uniform_33` on true BF16 local RMS (`8.19%` vs `8.47%` = **`−6.5%` error power**), and trends mildly better on unbiased `KL_ship` (`−3.5%` Asst `[−1.4e-4, +6.7e-5]`, `−16.7%` Tool `[−2.8e-4, +3.7e-5]`, all overall CIs cross zero; only `1–512` pos clears zero at `−22.4%`).
     - **`two_bucket_128` (`128×2/2 + 128×4/4`)** is **worse than `uniform_33`** on true BF16 local RMS (`9.32%` vs `8.47%` = **`+21%` error power**), flat on overall `KL_ship` (`+0.3%`), and **statistically worse (`+19.0%*`, CI `[+7.1e-6, +7.4e-5]`) at `4,097–8,192`**!
   - *Takeaway:* Never score a splice against a reference that shares tensors with a treated arm; always report `KL_ship` alongside `KL_fresh` and break out position bands (`1–512` carries 37% of mean KL from 4.6% of targets!), and use a full **BF16 teacher pass** to settle close calls cleanly.

2. **Job 2 (`data/overnight-early5-cascade/`): Compressing 5 early `2/3` layers simultaneously (`L1, L3, L4, L5, L7` down-only → `2/2`) produces NO runaway cascade and NO sharp KL cliff up to `128`/layer (`3,072 MiB`), with only mild monotonic creep in immediate `L08` router flips and Tool NLL.**
   - Because any perturbation at `L1` (even re-encoding `shipped` at the exact same bit width with a different Hessian) amplifies across 62 downstream top-8 routers to a `~19.2%` flip floor (`~0.0034` nats), all four arms sit inside the same `~3.3–3.5 × 10⁻³` KL band (`shipped = 0.003472`, `early_64 = 0.003408`, `early_96 = 0.003274`, `early_128 = 0.003493`). Neither `e96 − e64` (`−0.000134`, `16/36` groups worse, n.s.) nor `e128 − e64` (`+0.000084`, `19/36` groups worse, n.s.) is significant on Assistant KL — the `e96` dip is noise inside the `L1` butterfly-effect floor.
   - The real, clean monotonic signals are gentle: immediate `L08` router flips climb `1.44%` (`e64`) → `1.76%` (`e96`) → `2.08%` (`e128`), Tool Disagreement climbs `0.573% → 0.586% → 0.648%`, and Tool NLL climbs `0.32424 → 0.32453 → 0.32572` (`15/22` tool groups worse at `128` vs `64`, `Δ = +0.00148`, 95% CI `[+0.00004, +0.00396]`).
   - *Contrast with Exp 3 v2 (`L10` `3/3→2/2`):* Down-only `2/3 → 2/2` in `L1–L7` (`lw = 0.33`) is dramatically more forgiving than `3/3 → 2/2` (touching `up_proj`) in `L10` — safely supporting `64–96`/layer (`≤ 18%` fit exposure) with zero cascade blowup!

3. **Job 3 (`data/overnight-bf16-midlate/`): Filling the 6-layer blind spot (`L24, L28, L32, L48, L52, L56`, 96 new BF16 experts → 18 layers / 288 total BF16 experts) pinpoints the exact `2/3 ↔ 3/2` & `3/4 ↔ 4/3` reversal between `L24` and `L28` and uncovers a high-ROI `3/3 → 4/3` zone in `L48–L56`!**
   - `L24`: `2/3` still wins `10/16` (`3/2` wins `6/16`; `4/3` beats `3/4` on `6/16`).
   - **`L28`:** Already flipped! `3/2` beats `2/3` on **`12/16` (75%)**, and **`4/3` beats `3/4` on `11/16` (69%)** (`0.0503` vs `0.0568` median RMS, `−11.4%` — note HBP 3.25 assigned `L28` to `3/4`, so flipping `L28` to `4/3` is a free accuracy win at identical bytes!).
   - **`L48, L52, L56`:** **Unanimous `48 / 48` (100%!)** for BOTH `3/2 > 2/3` AND `4/3 > 3/4`!
   - **High-ROI `3/3 → 4/3` discovery in `L48–L56`:** Upgrading just `up_proj` (`3/3 → 4/3`, `+4 MiB/expert`) yields **`5.78–6.67` KL-weighted `ΔRMS²`/bit (×10⁻³)** — capturing **~68–70% of the entire `3/3 → 4/4` squared-error reduction for HALF the byte cost**, and delivering higher gain per bit than `L40`'s `3/3 → 4/4` (`4.07`/bit)! Notably, HBP 3.25 left `L52` and `L56` at uniform `3/3`, making hot/body `4/3` promotions in `L48–L56` one of the best per-bit investments in the entire model.

---

## 1. Job 1 — Whole-Layer `L40` Equal-Byte (`3.00 bpw` / `6,144 MiB`) Bit-Swap

![Overnight Job 1: Whole-layer L40 equal-byte bit-swap](../charts/overnight-l40-bitswap.png)

**Protocol:** Re-encoded all 256 `L40` experts (`lw = 1.812`, native `4/4`) cleanly from BF16 at `u4/d4`, `u3/d3`, cold-128 `u2/d2`, and mid-128 `d3u4` (down 3-bit calibrated on `u4`'s exact activations so `asym_43` has zero activation-Hessian mismatch). Ran a single-stream baseline prefix `L0..L39`, broadcast exact fp32 hidden states to 8 profile slots at `L40`, and ran `L40..L63` across all 8 profiles on the 38-session dev panel (`48,748` assistant / `16,044` tool tokens). Repeat drift: **`0.000000`**.

| Arm (`L40`, all 5 test arms = exact `6,144 MiB` = `3.0000 bpw`) | `2/2` Fit / Tool Exp. | Local BF16 RMS ↓ | Unbiased Asst `KL_ship` ↓ | Unbiased Tool `KL_ship` ↓ | `4K–8K` Asst `KL_ship` ↓ | Biased* Asst `KL_fresh` | Asst NLL ↓ | Asst Acc ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fresh_44` (`8,192 MiB` ref) | `0% / 0%` | `4.30%` | `0.000516` | `0.000222` | `0.000178` | `0.000000` | `0.64209` | `82.25%` |
| `uniform_33` (`256×3/3`) | `0% / 0%` | `8.47%` | `0.000684` | `0.000344` | `0.000223` | `0.000689` | `0.64193` | `82.24%` |
| **`three_bucket_64` (`64/128/64`)** | `5.3% / 8.0%` | **`8.19%` (`−6.5%` MSE)** | **`0.000660` (`−3.5%`)** | **`0.000286` (`−16.7%`)** | `0.000246` | `0.000549` | **`0.64187`** | **`82.27%`** |
| `three_bucket_96` (`96/64/96`) | `10.7% / 15.6%` | `8.87%` (`+9.7%` MSE) | `0.000691` (`+0.9%`) | `0.000359` (`+4.5%`) | `0.000263` | `0.000588` | `0.64218` | `82.24%` |
| `two_bucket_128` (`128×2/2+128×4/4`) | `18.2% / 24.5%` | `9.32%` (`+21.1%` MSE) | `0.000686` (`+0.3%`) | `0.000371` (`+8.1%`) | **`0.000265` (`+19.0%*`)** | `0.000563` | `0.64220` | `82.25%` |
| `asym_43` (`96×2/2+128×4/3+32×4/4`) | `10.7% / 15.6%` | `8.98%` (`+12.4%` MSE) | `0.000678` (`−0.9%`) | `0.000300` (`−12.6%`) | `0.000237` | `0.000560` | `0.64218` | `82.23%` |

*\*Why `KL_fresh` is biased here:* Each bucketed arm shares the exact byte-identical `4/4` tensors with `fresh_44` (`59%–82%` of traffic contributes `0` divergence by construction), whereas `uniform_33` shares none and pays $\varepsilon^2(3/3) + \varepsilon^2(4/4)$ everywhere. Against **shipped 3.25 (`4/4`, zero shared tensors)**, every overall contrast vs `uniform_33` crosses zero (`three_bucket_64`: `−3.5%` CI `[−1.4e-4, +6.7e-5]`, Tool `−16.7%` CI `[−2.8e-4, +3.7e-5]`), while `two_bucket_128` is **statistically worse (`+19.0%`, CI `[+7.1e-6, +7.4e-5]`) at `4,097–8,192`** — matching the unbiased true-BF16 local RMS picture cleanly! Full BF16 teacher KL is required to settle the exact `three_bucket_64` vs `uniform_33` magnitude.

---

## 2. Job 2 — 5-Layer Simultaneous Early Cascade Stress Test (`L1, L3, L4, L5, L7`)

![Overnight Job 2: 5-layer simultaneous early cascade](../charts/overnight-early5-cascade.png)

**Protocol:** Re-encoded `down_proj` only (`2/3 → 2/2` on `L1, L3, L4, L5`; `2/4 → 2/2` on `L7`; `up_proj` kept at native 2-bit) for the 640-expert union (`128`/layer, zero guard hits), creating a matched `fresh_native` baseline + `early_64` (`−1,536 MiB`), `early_96` (`−2,304 MiB`), and `early_128` (`−3,072 MiB`). Split-at-`L1` forward across all 63 layers, logging top-8 routing overlap at every layer `L1..L63`. Repeat drift: **`0.000000`**.

| Arm (5 early layers `L1,3,4,5,7` together) | Saved MiB | Fit Score Exp. / Layer | L08 Overlap vs fresh | L63 Overlap vs fresh | Asst `KL_fresh` ↓ | Tool `KL_fresh` ↓ | `4K–8K` Tool `KL_fresh` ↓ | Tool NLL ↓ | Tool Disagree ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fresh_native` (union control) | `0` | `0%` | `100.00%` | `100.00%` | `0.000000` | `0.000000` | `0.000000` | `0.32501` | `0.000%` |
| `shipped` (HBP 3.25) | `0` | `0%` | `98.46%` | `80.81%` | `0.003472` | `0.001673` | `0.000721` | `0.32539` | `0.524%` |
| **`early_64`** (`64/layer`) | `1,536` | `7.0–10.0%` | **`98.56%`** (`1.44%` flips) | **`80.96%`** | `0.003408` | `0.001648` | `0.000796` | **`0.32424`** | `0.573%` |
| **`early_96`** (`96/layer`) | `2,304` | `13.3–18.2%` | `98.24%` (`1.76%` flips) | `80.81%` | `0.003274` | `0.001432` | `0.000667` | `0.32453` | `0.586%` |
| `early_128` (`128/layer`) | `3,072` | `21.3–28.4%` | `97.92%` (`2.08%` flips) | `80.59%` | `0.003493` | `0.001597` | `0.000787` | `0.32572` | `0.648%` |

**Honest statistical breakdown (10,000-draw paired source-group bootstrap, 36 groups):**
- **No sharp KL cliff:** Perturbing `L1` (even re-encoding `shipped` at the same bit width) creates a `~0.0034` nat chaotic router-amplification floor across 62 downstream layers — ~15× larger than the bit-width delta between `64`, `96`, and `128`. Consequently, `early_96 − early_64` (`−0.000134`, 95% CI `[−0.000415, +0.000119]`, `16/36` groups worse) and `early_128 − early_64` (`+0.000084`, 95% CI `[−0.000200, +0.000442]`, `19/36` groups worse) both span zero cleanly. While `early_128 − early_96` clears 95% (`+0.000218`, CI `[+0.000039, +0.000469]`, `23/36` groups higher), that largely reflects comparing against `early_96`'s noisy dip (`0.00327`) rather than a cliff above `shipped` (`0.00347`) or `early_64` (`0.00341`).
- **Real, mild monotonic creep:** Two signals move cleanly with `64 → 96 → 128`: immediate `L08` router flips right after the 5 spliced layers (`1.44% → 1.76% → 2.08%`), Tool Disagreement (`0.573% → 0.586% → 0.648%`), and Tool NLL (`0.32424 → 0.32453 → 0.32572`, with `15/22` tool groups worse at `128` than `64`, `Δ = +0.001482`, 95% CI `[+0.000037, +0.003958]`).

**Design verdict:** Early `2/3 → 2/2` down-only compression across `L1–L7` is **highly forgiving** — zero runaway cascade even across 5 layers simultaneously! Capping early `2/3` layers around **`64–96` experts/layer (`≤ 18%` fit score exposure)** cleanly captures `~2.3 GiB` across these 5 layers while staying ahead of the mild `L08` flip and Tool NLL creep seen at `128`/layer.

---

## 3. Job 3 — 6-Layer Mid/Late BF16 Survey (`L24, L28, L32, L48, L52, L56`) & Complete 18-Layer Map

![Overnight Job 3 + Pilot-192: Complete 18-layer 288-expert BF16 depth curve](../charts/overnight-bf16-18layer.png)

**Protocol:** Captured baseline fit (`371,889` tok) and dev (`136,574` tok) inputs for `L24, L28, L32, L48, L52, L56`, selected 16 quartile-stratified experts/layer (`96` experts total), fetched BF16 weights, and measured all **7 widths (`2/2, 2/3, 3/2, 3/3, 3/4, 4/3, 4/4`)** cleanly with `H.clone()` against true BF16 outputs.

| Layer | HBP 3.25 Native | `lw` | `2/2` med | `2/3` med | `3/2` med | `3/3` med | `3/4` med | `4/3` med | `4/4` med | `3/2` beats `2/3` | `4/3` beats `3/4` | `3/3→4/3` Gain/bit | `4/3→4/4` Gain/bit |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **L24** | `3/3` | `0.611` | `0.1592` | **`0.1234`** | `0.1282` | `0.0809` | **`0.0614`** | `0.0646` | `0.0410` | `6/16` | `6/16` | `1.44` | `1.53` |
| **L28** | `3/4` | `0.926` | `0.1340` | `0.1137` | **`0.0997`** | `0.0677` | `0.0568` | **`0.0503`** | `0.0348` | **`12/16`** | **`11/16`** | `1.90` | `1.22` |
| **L32** | `3/3` | `1.241` | `0.1695` | `0.1332` | `0.1334` | `0.0849` | `0.0666` | `0.0667` | `0.0430` | `10/16` | `10/16` | `3.41` | `3.23` |
| **L48** | `4/3` | `1.510` | `0.1755` | `0.1454` | **`0.1267`** | `0.0889` | `0.0733` | **`0.0638`** | `0.0451` | **`16/16`** | **`16/16`** | **`5.78`** | `3.08` |
| **L52** | `3/3` | `1.359` | `0.1836` | `0.1570` | **`0.1289`** | `0.0928` | `0.0791` | **`0.0656`** | `0.0474` | **`16/16`** | **`16/16`** | **`5.87`** | `2.78` |
| **L56** | `3/3` | `1.227` | `0.1996` | `0.1750` | **`0.1403`** | `0.1026` | `0.0890` | **`0.0713`** | `0.0522` | **`16/16`** | **`16/16`** | **`6.67`** | `2.88` |

*Gain/bit = `1000 × lw × (RMS_before² − RMS_after²)` per `4 MiB` bit added.*

**Key structural discoveries across the full 18-layer / 288-expert BF16 dataset:**
1. **Exact orientation crossover is `L24 → L28`:** `down > up` (`2/3` & `3/4`) holds through `L24` (`120/128` experts across `L1–24`), flips decisively to **`up > down` (`3/2` & `4/3`) by `L28` (`12/16`)**, and becomes **100% unanimous (`48/48`) across `L48, L52, L56`**!
2. **`L28` is mis-oriented in HBP 3.25 (`3/4` → should be `4/3`):** Switching `L28` from `3/4` to `4/3` cuts median RMS by **`−11.4%`** (`0.0568 → 0.0503`) at **zero extra bytes**!
3. **`L48–L56` `4/3` is the highest-ROI 4-bit upgrade in the entire model:** Adding just `+1` `up` bit (`3/3 → 4/3`, `+4 MiB/expert`) buys **`5.78–6.67`/bit** — beating even `L40`'s `3/3 → 4/4` (`4.07`/bit) and capturing **~70% of the full `4/4` MSE drop at half the VRAM cost**!

---

## 4. Data & Reproduction Files

- Job 1 data: [`data/overnight-l40-bitswap/`](../data/overnight-l40-bitswap/) (`plan.json`, `scores.json`, `paired.json`, `local_summary.csv`, `overlap_summary.json`)
- Job 2 data: [`data/overnight-early5-cascade/`](../data/overnight-early5-cascade/) (`plan.json`, `scores.json`, `paired.json`, `overlap_trajectory.csv`)
- Job 3 data: [`data/overnight-bf16-midlate/`](../data/overnight-bf16-midlate/) (`plan.json`, `summary.csv`, `summary.json`, `experts/l{ll}e{eee}.json` for all 96 new experts)
- Scripts: [`tools/gemini_l40_bitswap_*.py`](../tools/), [`tools/gemini_early5_*.py`](../tools/), [`tools/gemini_midlate_*.py`](../tools/), [`tools/plot_overnight_results.py`](../tools/plot_overnight_results.py)
