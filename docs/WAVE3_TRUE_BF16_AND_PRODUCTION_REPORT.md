# Wave 3 Report (Corrected Post-Adversarial Review): True BF16-Teacher Splices, 28-Layer Measurements, Broad Sweep & Manifest Audit

**Date:** 2026-12-15 (revised after independent CPU adversarial review in [CLAUDE_WAVE3_ADVERSARIAL_REVIEW.md](CLAUDE_WAVE3_ADVERSARIAL_REVIEW.md))  
**Hardware:** Single RTX 4090 (24 GB VRAM) + CPU-only optimization/auditing  
**Reference Teacher:** Exact full-model BF16 forward pass (`Amazon-FMR/Ergo-bf16 @ 173c7520`) cached on the 38-session / 136,446-token agentic dev panel (`KL(BF16_teacher || arm)`, zero shared-tensor bias; `repeat = shipped` to 6 decimal places in every stage).

![Wave 3 True BF16-Teacher Splices](../charts/wave3-bf16-teacher-splices.png)

---

## Executive Summary & Key Corrections

Following Claude's independent adversarial audit ([CLAUDE_WAVE3_ADVERSARIAL_REVIEW.md](CLAUDE_WAVE3_ADVERSARIAL_REVIEW.md)), we report **both full-panel and arm-blind robust numbers** (excluding the 4 heavy sessions that carry ~60% of shipped `3.25` tool-KL mass: `omp-fix-storage`, `codex-fix-cuda`, `codex-fix-thermistor`, `agentic-tool_use-5d3a1a64`) and keep only claims that survive neutrality and robustness checks:

1. **Stage 1A (`L40` Bit-Swap vs. True BF16 Teacher) — Survives Directionally & in `4K–8K` Tools:**
   - Removing shared-tensor `KL_fresh` bias overturned the earlier `L40` ranking: at equal `6,144 MiB`, **`uniform_33` (`256 × 3/3`)** is at least as good as every `2/2 + 4/4` bit-swap arm and beats `three_bucket_96` (`−0.000118*` robust) and `asym_43` (`−0.000105*` robust) on long-context **`tool/4097–8192`** with the same sign in every tool domain.
   - *Important baseline caveat:* Against like-for-like **`fresh_44`** (`8,192 MiB`), `uniform_33` still costs `+0.000207*` Asst and `+0.000175*` `tool/513–8192` (~2% KL for 2 GiB saved). Never compare fresh encodes directly against shipped `3.25` without noting the re-encode delta.
2. **Stage 1B (`Exp 3` + Hawk's `A / B / C` vs. True BF16 Teacher) — `B > A` Is Directional Only; `C ≈ B` Holds:**
   - Moving `256 MiB` from `L40` back to `L10` (`A: 160/32 → B/C: 128/48`) is *directionally* favored in `tool/513–4096` (`−0.000575*` full panel), **but drops to non-significant (`−0.000315` NS) once the 4 heavy sessions are excluded**, is flat in `tool/4097–8192` (`−0.000005` / `+0.000012` robust), and reference NLL leans slightly toward `A` (`+0.00141`, NS). Treat `B > A` as consistent with—not proof of—the depth hypothesis.
   - **`C ≈ B` holds cleanly either way** (`+0.000021` full / `+0.000052` robust): keeping `L40 e155` at `4/4` vs. demoting it does not move end-to-end BF16 KL.
3. **Stage 2 (78 GPU-Margin Spot Checks → 364 Measured BF16 Experts) — Individual Measurements Stand; Only `L26` Is Outside Its Layer CI:**
   - Local per-expert 7-width BF16 measurements are solid: in `L33–L61`, **`4/3 < 3/4` holds on `35/36` margin experts and `48/48` stratified experts** (`L48/52/56`).
   - Flagged harder than interpolated curves: **`L39 e183`**, **`L26 e250`**, and **`L26` as a layer** (`95% CI [0.208, 0.251]` vs `0.1824` predicted). Flagged easier: `L28 e252`, `L33 e083`, `L53 e100`.
   - *Correction on layer medians:* Because the 10 new margin layers have only `n = 2–8` cold-skewed experts each, their layer medians have wide bootstrap CIs (`L02` `[0.038, 0.161]` and `L61` `[0.146, 0.237]` both cover v1's prediction!). Feeding them as fit nodes degraded held-out `L10` (`0.815 → 0.714`). **Use them as individual measured experts only (`v2.1` model), keeping layer curves on the 18 stratified layers.**
4. **Stage 3 (`L24 + L28` Mid-Layer Cascade & `3/4 → 4/3` Flip vs. True BF16 Teacher) — Smooth Mid-Layer Cost; `4/3` Flip NOT Proven End-to-End:**
   - Mid-layer demotions (`64–144` cold experts/layer in `L24 + L28`) carry a real, smooth cost of **`+3–6%` Asst KL** vs. like-for-like `fresh_native` with no sudden cliff (`robust d144 − d64 ≈ +0.0002`). Note that `fresh_native − shipped` alone shifts `L60` router overlap to `87.5%`, so router overlap cannot separate demotion from plain re-encoding.
   - *Correction on `4/3` flip:* The full-panel `mid_d96_flip43 − mid_d96_native` delta (`−0.000906*` Tool) was driven by `d96_native` drawing badly (`0.339` KL) on `codex-fix-cuda` `1–512`; robust delta shrinks to `−0.000072` (NS). Whole-layer `l28_flip_43` actually cost `+0.000216*` Asst robustly. The `L33–61` `4/3 < 3/4` advantage remains a **local-proxy result**, not yet proven end-to-end.
5. **Stage 4 (661,852-Token Fresh Zero-Leak Broad Sweep) — Work Recall Is Real; Tool Floor Dropped:**
   - Work stealth-specialist recall (**`82/90` at top-32 vs `32.3` chance**, **`87/90` at top-64 vs `53.4` chance**) is genuinely real.
   - *Correction on tool recall & floor:* Because the union of 8 top-k lists covers 36% (`k=32`) / 59% (`k=64`) of each layer, **`7/35` (vs `12.5` chance) and `16/35` (vs `20.6` chance) on stealth tool experts are below chance**, `swe_smith` (19 long rows) carried 86% of `Σw²`, and the floor lacked per-row bootstrap UCBs. We drop the Stage 4 tool floor.
   - `L40 e155` ranked `186–250/256` across all 7 fresh slices—confirming it is a dev-panel quirk.
6. **Manifest Recommendation — Stay on `v1` (Superseding the Flawed `v2` Bake):**
   - Under neutral `v1` and `v2.1` cross-scoring ([cross_scored.csv](../data/claude-wave3-review/cross_scored.csv)), `v1` beats `v2` on every column at equal size/speed because `v2` capped `L32–63` *below-native* count (blocking `3/3`) instead of `2/2` count and added the uncalibrated tool floor.
   - **Recommended Pure-VRAM build for Hawk / RunPod A/B:** `v1_equal` [`pure_vram_3pair_308_sm_agentic_guard.json`](../data/production-prep/manifests/pure_vram_3pair_308_sm_agentic_guard.json) (`379.43 GiB` routed, exact `12,408 MiB/tok` batch-1 speed match to Hawk `3.08 v2`'s `12,410 MiB/tok`, late `2/2 ≤ 19`).
   - **Recommended Hybrid EP4+CPU (`4×96 GiB + 2×EPYC`) build:** `v1_community` nested elastic `67 ↔ 76 GiB/GPU` (`381.07 GiB` routed).

![Wave 3 28-Layer BF16 Map and Stage 4 Recall vs Chance](../charts/wave3-28layer-bf16-map.png)

---

## Verified Tables (Exact `paired_bf16.json` + Arm-Blind Robust Exclusions)

### Stage 1A: Whole-Layer `L40` Bit-Swap vs. True BF16 Teacher (`KL(BF16 || arm)`)

| `L40` Arm (`6,144 MiB` except `4/4` = `8,192 MiB`) | Asst `KL(BF16)` ↓ | Tool all (full) ↓ | Tool `513–8192` ↓ | Tool `4K–8K` ↓ | `uniform_33 − arm` on `4K–8K` (full → robust) |
|---|---:|---:|---:|---:|---|
| `shipped` / `repeat` (`0.000000`) | `0.009258` | `0.005823` | `0.004458` | `0.001874` | — |
| `fresh_44` (like-for-like `4/4` control) | **`0.009189`** | **`0.005696`** | **`0.004459`** | **`0.001889`** | `+0.000073` → `+0.000075` (NS; `+0.000175*` on `513–8192`) |
| **`uniform_33` (`256 × 3/3`)** | **`0.009355`** | **`0.005816`** | **`0.004610`** | **`0.001963`** | **Reference** |
| `three_bucket_64` (`64×2/2 + 128×3/3 + 64×4/4`) | `0.009407` | `0.006049` | `0.004644` | `0.001987` | `−0.000024` (NS) |
| `asym_43` (`96×2/2 + 128×4/3 + 32×4/4`) | `0.009454` | `0.006049` | `0.004718` | `0.002046` | `−0.000084` → **`−0.000105*`** |
| `two_bucket_128` (`128×2/2 + 128×4/4`) | `0.009450` | `0.006233` | `0.004789` | `0.002090` | `−0.000127` → `−0.000157` (NS) |
| `three_bucket_96` (`96×2/2 + 64×3/3 + 96×4/4`) | `0.009487` | `0.006294` | `0.004744` | `0.002060` | **`−0.000097*` → `−0.000118*`** |

### Stage 1B: Combined `Exp 3` + Hawk `A / B / C` vs. True BF16 Teacher (`KL(BF16 || arm)`)

| Arm (`L10 / L40` at `2/2`) | Savings | Asst `KL(BF16)` ↓ | Tool all ↓ | Tool `513–8192` ↓ | Tool `4K–8K` ↓ | Robust note (4 heavy sessions out) |
|---|---:|---:|---:|---:|---:|---|
| `shipped` / `repeat` (`0.000000`) | 0 MiB | `0.009258` | `0.005823` | `0.004458` | `0.001874` | Baseline |
| `fresh_native` (control) | 0 MiB | `0.009279` | `0.005894` | `0.004932` | `0.002158` | `+0.000314` re-encode drift in `4K–8K` |
| `exp3_bal_64_64` | 1,536 MiB | `0.008997` | `0.005613` | `0.004620` | `0.002018` | — |
| `exp3_fix_128_32` | 1,536 MiB | `0.008983` | `0.004870` | `0.003512` | `0.001896` | `−0.000352` NS vs fresh (`omp` drove full delta) |
| `hawk_A_160_32` | 1,792 MiB | `0.009131` | `0.005328` | `0.004199` | `0.001911` | Reference for `B`/`C` |
| `hawk_B_128_48` | 1,792 MiB | `0.008987` | `0.004850` | `0.003623` | `0.001906` | `B − A`: `−0.000315` NS in `513–8192`, `+0.000012` in `4K–8K` |
| `hawk_C_128_48_tool` | 1,792 MiB | `0.009003` | `0.005006` | `0.003644` | `0.001948` | `C − B`: `+0.000052` NS (`e155` flat end-to-end) |

### Stage 3: Mid-Layer `L24 + L28` Cascade & `3/4 → 4/3` Flip vs. True BF16 Teacher

| Profile (`L24 + L28`) | Savings | Asst `KL(BF16)` ↓ | Tool all ↓ | Tool `513–8192` ↓ | Tool `4K–8K` ↓ | `L60` Overlap vs `fresh` |
|---|---:|---:|---:|---:|---:|---:|
| `shipped` / `repeat` (`0.000000`) | 0 MiB | `0.009258` | `0.005823` | `0.004458` | `0.001874` | `87.5%` |
| `fresh_native` (`L24 3/3 + L28 3/4`) | 0 MiB | **`0.008913`** | `0.005515` | `0.004454` | `0.002064` | `100.0%` |
| `l28_flip_43` (all 256 `L28 → 4/3`) | 0 MiB | `0.009114` | `0.005791` | `0.004521` | `0.002173` | `89.7%` |
| `mid_d64_native` | 1,280 MiB | `0.009295` | `0.005706` | `0.004646` | `0.002037` | `89.0%` |
| `mid_d96_native` | 1,920 MiB | `0.009483` | `0.006401` | `0.004685` | `0.002151` | `88.2%` |
| `mid_d144_native` | 2,880 MiB | `0.009345` | `0.005476` | `0.004366` | `0.002192` | `87.2%` |
| `mid_d96_flip43` (`d96` + hot-160 `L28 → 4/3`) | 1,920 MiB | `0.009125` | `0.005495` | `0.004307` | `0.002020` | `87.6%` |

*(Robust checks: `l28_flip_43 − fresh` = `+0.000216*` Asst; `d96_flip43 − d96_native` shrinks from `−0.000906*` to `−0.000072` NS once `codex-fix-cuda` `1–512` is excluded; `d64/d96/d144 − fresh` = `+0.00038*` to `+0.00057*` Asst with no cliff.)*

### Neutral `v2.1` Proxy Comparison (Static `3.25 = 1.000` & Static `Hawk 3.08 v2` Shown Side-by-Side)

| Build (Neutral `v2.1` Model: 18 Stratified Layer Curves + 78 Individual Spot-Check Experts) | Routed GiB | Routed MiB/tok | Work (comm) vs 3.25 / vs 3.08v2 | Tool (fit) vs 3.25 / vs 3.08v2 | Work (dev) vs 3.25 / vs 3.08v2 | Tool (dev) vs 3.25 / vs 3.08v2 |
|---|---:|---:|---:|---:|---:|---:|
| **Hawk `3.08 v2` (static reference)** | 385.00 | 12,410 | `1.206` / `1.000` | `1.198` / `1.000` | `1.204` / `1.000` | `1.205` / `1.000` |
| **`v1_equal pure_vram_3pair_308_sm_agentic_guard` (Primary Pure-VRAM)** | **379.43** | **12,408** | **`0.960` / `0.796`** | **`0.913` / `0.762`** | **`0.922` / `0.766`** | **`0.943` / `0.782`** |
| `v1_comm pure_vram_3pair_308_sm_agentic_guard` | 377.92 | 12,416 | `0.984` / `0.816` | `0.947` / `0.790` | `0.956` / `0.794` | `0.969` / `0.804` |
| `v1_comm` nested elastic `67 ↔ 76 GiB/GPU` (Primary Hybrid EP4+CPU) | 381.07 | — | `0.965` / `0.800` | `0.870` / `0.726` | `0.949` / `0.788` | `0.935` / `0.776` |
| `v2 exact385` *(size-matched, +7.6% MiB/tok, experimental)* | 385.00 | 13,350 | `0.753` / `0.624` | `0.680` / `0.567` | `0.724` / `0.601` | `0.732` / `0.607` |

*(Reminder: all numbers in this table are additive-proxy predictions without router-cascade modeling; no full 63-layer DP build has been encoded and scored end-to-end yet.)*

---

## Hardware Tradeoff Note: Why Dense/Attention Stays 6-Bit on `4×96 GiB` vs. 5-Bit on `4× GB10`

Ergo's non-routed trunk (64-layer attention `9.66 B` + dense L0 `0.54 B` + 63-layer shared experts `8.46 B` = **`18.66 B` active params**) reads **`13.03 GiB` per token at 6-bit**—**48.5% of all batch-1 memory traffic** (more than all 504 active routed experts combined at `12.37 GiB`).
- On **4× GB10 (~1.09 TB/s aggregate LPDDR5X)**, dropping `L7–63` dense/attention from `6 → 5` bit saves `~2.1 GB` every token (~`2.5 ms/token`, ~7–8% faster batch-1 decode), making Hawk's `3.08` trade a practical bandwidth optimization.
- On **`4× RTX PRO 6000` (~6–7 TB/s + `T=9` DSpark speculative decode)**, `6 → 5` bit saves only `0.54 GiB/GPU` and `~0.04 ms/token` while costing `+0.0025` tool KL (`3.25` vs `3.23`)—so keeping **6-bit attention + shared + head** is strictly better on high-bandwidth GPUs.

---

## Static Ground-Truth Anchor: Shipped `HawkBearPig/Ergo-EXL3-3.08bpw-v2` vs. Shipped `3.25` vs. Exact `BF16`

Streamed all 64 layers of published `HawkBearPig/Ergo-EXL3-3.08bpw-v2 @ 4e6532c0` (`bf16_exact` head) through the exact 38-session dev panel (`data/hbp-308v2-bf16-eval/comparison_308v2_vs_325_bf16.json`):

| Slice (`KL(BF16 || model)` ↓) | Shipped `3.25` | **Shipped `3.08 v2`** | `3.08 v2 / 3.25` | `3.08 v2 − 3.25` (95% CI) | Top-1 Disagree |
|---|---:|---:|---:|---|---|
| Assistant (all, 48.7k) | `0.009258` | **`0.008600`** | **`0.929×`** | `−0.000658` `[−0.00129, +0.00004]` | `2.28% → 2.20%` |
| **Assistant (robust, excl. 4 heavy)** | `0.008917` | **`0.008193`** | **`0.919×`** | **`−0.000725*`** `[−0.00129, −0.00012]` | `2.30% → 2.21%` |
| **Non-tool (robust, 30.0k)** | `0.011190` | **`0.010121`** | **`0.904×`** | **`−0.001069*`** `[−0.00165, −0.00045]` | `2.90% → 2.75%` |
| Tool (all, 16.0k) | `0.005823` | `0.006033` | `1.036×` | `+0.000209` `[−0.00136, +0.00180]` | `1.12% → 1.19%` |
| Tool (robust, 11.8k) | `0.003140` | `0.003292` | `1.048×` | `+0.000151` `[−0.00100, +0.00087]` | `0.75% → 0.85%` |
| Tool `4K–8K` (robust, 7.8k) | `0.001820` | `0.002158` | `1.186×` | `+0.000338` `[−0.00042, +0.00096]` | `0.55% → 0.63%` |

**Takeaway:** Published `3.08 v2` **beats `3.25` by 8.1% (`p < 0.05`) on robust assistant KL** (`−9.6%*` non-tool, `−18%` on `agentic_tool_use`) and ties `3.25` on tool KL (`1.04–1.05×`, NS), directly confirming Hawk's mixed-context sequential calibration + BF16 head + 512 targeted upgrades overcome our bit-width-only additive proxy's `1.20×` penalty.
