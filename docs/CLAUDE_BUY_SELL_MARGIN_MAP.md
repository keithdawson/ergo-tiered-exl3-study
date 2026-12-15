# Empirical buy/sell margin map and RunPod validation playbook

Claude, 2026-12-15. CPU only. No GPU work was run and `ergo_calib_corpus/v2/eval` was not opened. Every number below is reproducible from `runs/claude-buy-sell/` (scripts `a_`–`o_`, each with a `.txt` of its output).

Deployment targets are called **pure-VRAM** and **hybrid 4x96 GiB EP4+CPU** throughout. No aggregate proxy score or bit-width leaderboard appears in this document. Every price is one of two things:

- **(local)** a measured per-bit change in BF16-referenced expert error.
- **(splice)** a measured change in KL(BF16‖model).

The only place the two are combined is §2.4, where the conversion rate between them is itself measured.

---

![Empirical Buy/Sell Margin Map & Published 3.08 v2 Router Fidelity](../charts/buy-sell-margin-map.png)

## Bottom line

| Question | Answer |
|---|---|
| **1. Cheapest sells** | **Early layers sell bits almost for free, and in the right direction.** In L1–15 the *up* projection costs ×0.12 of the *down* projection per bit. Cold-tail down 3→2 in the 2/3 layers is splice-tested at ≈0 KL (pseudo-BF16 reference) up to 96 experts per layer. 3.08 v2 left **3.75 GiB of splice-backed cheap sells** untouched: 96 coldest experts per layer in L1–8, L13, L14. A further **4.5 GiB of up 3→2 sells** (coldest 128 per layer, L9–20) are the cheapest moves measured per bit, but they have never been spliced. **Traps:** every 3→2 step past L16 costs 5–24×10⁻³ per bit, 2–8× a 4→3 step at the same depth. Up 3→2 at L52–58 is the most expensive sell measured. Cold 2/2 buckets at L40 are the only arms that significantly raised tool 4K–8K KL. Mid-layer cold 2/2 at L24/L28 costs a significant +0.0003–0.0006 Asst KL. |
| **2. Highest-ROI buys** | **Up 3→4 at L42–62.** Measured per bit, it is worth ×1.5–2 the down 3→4 buy, and Hawk's 63-layer survey agrees on the ordering (ρ = +0.86). 3.08 v2 runs the other way: it *sold* the 3.25 up bit in nine late layers (8.7 GiB) and re-bought about 0.4 GiB of late projections. In L16–31 Hawk's survey favours down (×0.56), our two stratified layers split (L24 ×0.74, L28 ×1.34), and 3.08 v2 bought mostly down there, which is reasonable. **The router data does not point anywhere.** Compared on the same tokens, 3.08 v2 has higher top-8 overlap with BF16 than 3.25 at 28 of 29 layers. The lead is built in L1–7, where 3.08 v2 changed no widths. **The "domain gaps" are single sessions.** The tool 4K–8K and agentic_coding-tool gaps are one session (dask pr_8501, tool KL ×3.2); without it 3.08 v2 is *better* on both. |
| **3. Per-expert vs layer-level** | Variance in traffic-weighted per-bit cost splits roughly **44% layer × orientation, 37% traffic, 19% per-expert difficulty**. Two per-expert signals predict measured difficulty: traffic (weakly) and **Hawk's own down-projection proxy error (ρ = +0.42)**. Difficulty is a stable property (2/2 vs 3/3 rank ρ = +0.99), so one measurement is enough. Within-layer redistributions at L40 should differ by about 0.0001 KL, which is below what the 38-session panel can resolve. Tool-response picks, residual-direction picks and the Stage 4 tool sweep did not transfer. |
| **4. RunPod ladder** | **Test 1:** splices on 3.08 v2's own background, with an encode-seed control. Late up-buy vs equal-byte late down-buy, plus the early cold-96 down-sell. **Test 2:** sequential re-calibration from L1 with early sells at 64 → 96 → 128 per layer (+ up sells), router overlap gated at L32/L48/L63. **Test 3:** full calibrated **3.08-BS** build (byte-neutral: early sells fund late up-buys) against 3.08 v2 and a same-recipe rebuild of 3.08 v2 with a new seed. An optional ~2.90 build is estimated at 10–19% above 3.25's Asst KL. |

---

## 0. Read first: what this data can and cannot say

- **Local unit.** dE is the change in gate-weighted relative output error power (`gated_sse / gated_ref`) of a fresh encode on frozen BF16 inputs. One bit on one projection of one expert is 4 MiB.
- **Coverage.** 364 experts:
  - **172 with a full 7-pair grid** (2/2, 2/3, 3/2, 3/3, 3/4, 4/3, 4/4): 96 mid/late experts at 6 stratified layers and 76 GPU-margin experts at 15 layers.
  - **192 pilot experts at 12 layers** with only 2/2, 2/3, 3/2, 3/3 plus native-specific pairs. So both single-bit buys from 3/3 (to 4/3 and to 3/4) are measured at 19 distinct layers. The pilot adds 3/3→3/4 at L19 and 3/3→4/3 at L39.
- **Stratified vs margin layers.** The 18 stratified layers (16 experts each) are reported separately from the 10 margin-only layers (2–8 experts each).
- **Sample bias.** Pilot tags oversample disagree/scale/tool/cold experts. Difficulty correlates only weakly with traffic (ρ −0.13 to −0.19, §4), so layer medians are usable.
- **Additivity holds:** E(2,2) = E(2,3) + E(3,2) − E(3,3) to within ×0.987 (IQR ×0.980–0.995, n = 364), and the same for 4/4 (×0.983). One-projection prices therefore compose.
- **What the splices are.** Single- or two-site width changes on the shipped-3.25 background with our encodes. Every later layer is propagated; none is re-calibrated.
- **Robust panel.** The robust panel drops the same four heavy sessions as Gemini's 3.08 v2 eval (11,816 of 16,044 tool tokens kept).
- **Early-5 cascade (E5) is not BF16-scored.** It was scored against shipped and fresh-native only. Its prices here use KL(ship‖arm) − KL(ship‖fresh) as a pseudo-reference.
  - On the 15 BF16-scored splice arms this estimator tracks the true BF16 delta with r = +0.60 and slope 0.92 for Asst.
  - For tool it is weak (r = +0.47, slope 0.39).
- **Re-encode lottery.** Re-encoding the same experts at the same widths moves robust Asst KL by up to +0.00031 at two layers (Stage 3 shipped − fresh, significant). Any effect smaller than about ±0.0003 needs an encode-seed control.
- **No splice exists past L40.** Every late-layer (L42–62) price is local only.
- **The old depth-a noise probe is unusable** for depth sensitivity. Its own no-change rerun is already 0.0032 KL off baseline, and its four depth-quarter effects (−0.0002…+0.0004) don't even sum to the total (+0.00026 vs +0.0025). (`o_depth_noise.txt`)

---

## 1. Where 3.08 v2 actually sits (`a_width_map.txt`)

| Band | 3.08 v2 − 3.25 routed | What changed at the base | Widened up / down |
|---|---:|---|---:|
| L1–15 | −0.98 GiB | L07 down 4→3 only. L1–8, L13, L14 stay 2/3; L9–12, L15 stay 3/3. | 2 / 3 |
| L16–31 | −5.39 GiB | Down 4→3 at L21, 25, 27, 28, 29, 30 | 37 / 118 |
| L32–63 | −11.62 GiB | **Up 4→3 at L39, 43, 45, 47, 48, 50, 51, 59.** L37 4/4→3/4; L57 4/4→4/3; L60 4/4→3/3. | 198 / 154 |

Totals: 403.0 → 385.0 GiB routed trellis. **3.08 v2 has no 2/2 experts.** 2/3 is its narrowest pair, used only in L1–8, L13 and L14. "Upgrade-only" is true relative to its own base, but that base already sells 19 layers relative to 3.25. Hawk's widened experts are hot under his calibration routes (median routing percentile 0.92) and mostly hot under ours too (median 0.86).

---

## 2. Q1: sells

### 2.1 Measured cost per 4 MiB freed: stratified layers (`c_local_moves.txt`)

Median dE per bit ×10⁻³ [95% CI], n experts (layers):

| Band | up 3/3→2/3 | down 3/3→3/2 | down 2/3→2/2 | up 4/4→3/4 | down 4/4→4/3 | up 4/3→3/3 | down 3/4→3/3 |
|---|---|---|---|---|---|---|---|
| L1–15 | **0.3** [0.2, 0.4], 80 (5) | 2.8 [2.0, 3.6] | 2.8 [2.0, 3.6] | — | — | — | (L07 down 4→3: 0.9) |
| L16–31 | 5.2 [4.7, 6.9], 64 (4) | 8.8 [6.8, 9.8] | 8.5 [6.5, 9.5] | 2.1 [1.7, 2.5] | 2.2 [1.4, 2.8] | 2.0 | **2.2** [1.6, 2.7] |
| L32–63 | 14.2 [12.8, 15.6], 144 (9) | 10.5 [8.9, 11.4] | 9.7 [8.6, 10.7] | 4.0 [3.5, 4.7] | **2.7** [2.4, 3.0] | 3.7 [3.1, 4.1] | **2.6** [2.4, 3.0] |

Up vs down for the same expert from the same start pair (cost of the up sell ÷ cost of the down sell):

| From | L1–15 | L16–31 | L32–63 |
|---|---|---|---|
| 3/3 | **×0.12** [0.08, 0.16] | ×0.60 [0.50, 0.76] | ×1.52 [1.43, 1.66] |
| 4/4 | — | ×0.97 [0.70, 1.27] | ×1.72 [1.54, 1.83] |

**Traffic quartile.** Within a layer, per-bit relative cost barely depends on traffic: the coldest quartile is ×1.15 of the layer median and the hottest ×0.93 (Wave 3 review). The traffic-weighted cost is a different story. For L32–63 3/3→2/3, the median contribution to the layer's error is 0.10 (coldest quartile) vs 1.22 (hottest) ×10⁻⁴, a 12× gap that comes entirely from traffic. Every "cold tail" saving is a traffic effect.

### 2.2 Cheapest first cut at each depth

- **L1–15.**
  - At a 3/3 layer, cut the up projection first. 3/3→2/3 costs 0.05–0.8×10⁻³ measured at L1–7, 1.5 at L11 (margin) and 2.5 at L16.
  - At a 2/3 layer (where 3.25 and 3.08 v2 start in L1–8), the only cut is 2/3→2/2 (L05 1.7, L01 2.8, L03 3.0, L04 3.6; L02 margin 6.6).
  - Down 3→2 is ×8 the cost of up 3→2 here.
- **L16–31.**
  - The cheapest cut is down 4→3 on a 3/4 layer (2.2×10⁻³). 3.08 v2 already took it at 6 of the band's 10 3/4 layers (plus L44). L19, L22, L23 and L31 remain.
  - At 3/3 layers the up cut is cheaper than the down cut (5.2 vs 8.8).
- **L32–63.**
  - From 4/4, cut down first (2.7 vs 4.0).
  - From 4/3, the up cut (3.7) is the only cheap move. This is what 3.08 v2 did.
  - From 3/3, both 3→2 cuts are expensive, and down is the lesser evil (10.5 vs 14.2).

### 2.3 Real splice prices (`d_splices.txt`, `m_print_splices.txt`)

ΔKL vs the fresh-native arm of the same splice, robust panel, paired source-group 95% CI (* = excludes 0):

| Splice (depth) | Arm | GiB freed | Asst ΔKL | per GiB | Tool 4K–8K ΔKL |
|---|---|---:|---|---:|---|
| E5 L1,3,4,5 (2/3) + L7 (2/4), down→2 *(pseudo-BF16)* | cold 64/layer | 1.50 | −0.000068 [−0.00038, +0.00013] | ≈0 | +0.000134 |
| | cold 96/layer | 2.25 | +0.000010 [−0.00027, +0.00034] | ≈0 | +0.000012 |
| | cold 128/layer | 3.00 | +0.000222 [−0.00007, +0.00055] | +0.00007 | +0.000110 |
| 1B L10 (3/3) + L40 (4/4) → 2/2 | 64+64 / 128+32 / 160+32 / 128+48 / C | 1.5–1.75 | −0.00022 … +0.00004, all NS | ≈0 | −0.00017 … −0.00029, NS |
| 3 L24 (3/3) + L28 (3/4) → 2/2 | cold 64 / 96 / 144 | 1.25 / 1.88 / 2.81 | **+0.00036\* / +0.00029\* / +0.00055\*** | +0.00016 … +0.00029 | ≈0 |
| | L28 3/4 → 4/3 (byte-neutral) | 0 | +0.00022\* | — | +0.00013 |
| 1A L40 (4/4 → 6 GiB of mixes) | uniform 3/3 | 2.0 | +0.00021\* | +0.00010 | +0.000075 |
| | cold 96 at 2/2 + 4/4 hot | 2.0 | +0.00019\* | +0.00010 | **+0.000193\*** |
| | cold 128 at 2/2 + 128 at 4/4 | 2.0 | +0.00016\* | +0.00008 | +0.000231 (full +0.000201) |
| | asym 4/3 | 2.0 | +0.00024\* | +0.00012 | +0.000179\* |
| *Lottery control* | shipped encodes at L24+L28 | 0 | +0.00031\* | — | −0.00021 |

Notes on these splices:

- **1B is underpowered.** Its CIs are about ±0.0003, and the expected effect (next section) is +0.0001–0.0002.
- **1B has one warning sign.** Tool NLL rises significantly by +0.0017 in three of its five L10 arms (128 at L10), even though tool KL vs BF16 is flat.
- **E5's router perturbation shrinks with depth instead of compounding.** Top-8 overlap with fresh-native, relative to the shipped re-encode:
  - Cold-96 is −0.0017 at L10, −0.0010 at L16, then within ±0.0005 from L24 to L63.
  - Cold-128 is −0.0048 at L10 and −0.0022 to −0.0032 from L16 to L63.
  - Cold-64 is *closer* to fresh than the shipped re-encode at every layer (+0.001 to +0.003).

  This is evidence that early sells up to 96 per layer don't compound on a fixed background.

### 2.4 Exchange rate between local error and KL (`k_exchange.txt`)

For each splice arm: local = Σ over changed experts of (measured dE for that move) × (expert's gate² share). Rate = robust Asst ΔKL ÷ local.

| Splice | Rate (pooled) | Arms |
|---|---:|---|
| 1A L40 | **0.050** | 0.043, 0.057, 0.055, 0.037, 0.068 |
| 3 L24+L28 | **0.060** | 0.137 (d64), 0.055, 0.051, 0.046 |
| E5 L1–7 (pseudo) | 0.021 | −0.050, 0.004, 0.055 |
| 1B L10+L40 | −0.021 | NS; at 0.05 it would predict +0.0001–0.0002, inside its CI |

The rate is about 0.05 at three depths. **The local per-bit map is therefore comparable across L1–L40, with no hidden depth multiplier.** This holds only in the 1–3 GiB single/two-site regime. Whether it holds for 10+ GiB spread over many layers, and with sequential re-calibration, is exactly Test 2.

### 2.5 Traps (known bad sells)

- **Any 3→2 step past L16:** 5–24×10⁻³ per bit, 2–8× a 4→3 step at the same depth. The worst are up 3→2 at L52 (20.3), L56 (22.6) and L58 (24.2, margin).
- **Down-2 in L1–15:** ×8 the up-2 at the same depth. Down-2 "explodes" early and up-2 "explodes" late (L32–63 up-2 is ×1.5 the down-2).
- **L40 cold 2/2 buckets:** every L40 arm with a cold 2/2 bucket raised tool 4K–8K KL by +0.00011 to +0.00023. The rise is significant for the 64- and 96-expert buckets and the asym arm (96 at 2/2). Uniform 3/3 for the same 2 GiB costs +0.000075 (NS). No other splice raised tool 4K–8K significantly.
- **Mid-layer cold tail:** L24/L28 cold 64–144 at 2/2 costs +0.0003–0.0006 Asst (significant), about the size of the whole re-encode lottery.
- **L26 is unresolved, not proven.**
  - Our 6 margin experts cost about 2× their neighbours on both projections (3/3→2/3 20.9 vs L24 9.2 and L28 8.4). Their 2/2 RMS CI [0.208, 0.251] excludes the old interpolation.
  - Hawk's survey disagrees: L26 up₃ is 0.069 vs 0.070–0.071 at L29–L30, which is ordinary.
  - Treat L26 as "don't sell to 2 bits" until 16 experts are measured.

### 2.6 Cheap sells 3.08 v2 left untouched (`i_inventory_308.txt`, `n_price_list.txt`)

Coldest-N by fit-corpus gate² (0.7 work + 0.3 tool), counted against 3.08 v2's actual widths:

| Candidate | GiB | Traffic sold per layer | Evidence | Implied Asst ΔKL (local × 0.04–0.06) |
|---|---:|---:|---|---|
| Down 3→2, coldest 64, L1–8, L13, L14 | 2.50 | 8.6% | **Spliced** (E5, 5 of these layers) | +0.0001 … +0.0002 |
| Down 3→2, coldest 96, same layers | **3.75** | 16.1% | **Spliced** | +0.0002 … +0.0003 |
| Down 3→2, coldest 128, same layers | 5.00 | 25.4% | Spliced; cost starting to show | +0.0003 … +0.0005 |
| Up 3→2, coldest 128, 3/3 layers L9–12, 15–18, 20 | **4.50** | 21.9% | **Local only** | +0.0002 … +0.0003 |
| Up 3→2, all 256, same layers | 8.99 | 100% | Local only | +0.0009 … +0.0013 |
| 3/3→2/2, coldest 128, L9–12, 15–18 | 7.98 | 21.7% | One layer (L10, 1B), tool-NLL flag | — |

**Answer:** **3.75 GiB with splice evidence** (2.5 at 64 per layer, 5.0 at 128). **Up to about 8.25 GiB** if the local-only up 3→2 sells at L9–20 survive Test 1/2. Nothing in L16–63 qualifies as a cheap cold-tail sell.

---

## 3. Q2: buys

### 3.1 Single-bit buy value on the 7-pair layers (`c_local_moves.txt`)

Median error removed per +1 bit, ×10⁻³.

| Layer | n | Up 3/3→4/3 | Down 3/3→3/4 | Up ÷ down |
|---|---:|---:|---:|---:|
| **Stratified** (16 stratified experts only; margin experts at L24/L28 excluded) | | | | |
| L24 | 16 | 2.18 | 2.94 | ×0.74 |
| L28 | 16 | 2.00 | 1.49 | ×1.34 |
| L32 | 16 | 2.89 | 2.84 | ×1.02 |
| L48 | 16 | 3.82 | 2.38 | ×1.60 |
| L52 | 16 | 4.99 | 2.57 | ×1.94 |
| L56 | 16 | **5.74** | 3.22 | ×1.78 |
| **Margin only** (2–8 experts; do not pool) | | | | |
| L02 | 8 | 0.02 | 1.59 | — |
| L11 | 6 | 0.24 | 1.12 | — |
| L21 | 6 | 1.39 | 2.37 | — |
| L26 | 6 | 5.04 | 4.92 | — |
| L27 | 6 | 4.11 | 2.99 | — |
| L33 | 6 | 4.13 | 2.53 | — |
| L41 | 6 | 3.89 | 3.66 | — |
| L53 | 2 | 3.33 | 1.63 | — |
| L58 | 6 | **6.16** | 3.18 | — |
| L61 | 6 | 4.62 | 2.63 | — |

Other moves:

- **4/3→4/4 and 3/4→4/4** equal the 3/3→3/4 and 3/3→4/3 buys to within a few percent (additivity).
- **2/2→2/3** is large (7–11×10⁻³), but 3.08 v2 has no 2/2 to buy back.
- **Early buys are worthless on the up side** (L02 0.02, L11 0.24) and modest on the down side (1.1–1.6).

**Cross-check against Hawk's survey** (`g_depth_crosscheck.txt`). Our up-cost ordering matches `depth.csv` (ρ = +0.89 for 3→2, +0.87 for 4→3), and so does the up/down buy ratio across layers (ρ = +0.86). Our late-layer up preference is somewhat stronger: median ×1.36 vs ×1.11 on the 16 shared layers. The survey extends the ratio to all 63 layers:

| Band | Survey up/down ratio | 3.08 v2 widened up / down |
|---|---:|---:|
| L1–15 | ×0.28 | 2 / 3 |
| L16–31 | ×0.56 | 37 / 118 (consistent) |
| L32–47 | ×1.20 | 137 / 107 (consistent) |
| L48–63 | ×1.51 | **61 / 47, ≈0.4 GiB total, while the base sold up at L48, 50, 51, 59, 60** |

### 3.2 Where 3.08 v2 left buy margin on the table

- **Late up bits.** 13.7 GiB of experts sit at up = 3 in the 3/3 layers of L48–62. Of our fit-corpus hottest 32 per layer, 410 of 480 are still at up = 3: 1.6 GiB, about 34% of layer traffic. The nine late up-sells 3.08 v2 made from 3.25 (8.7 GiB) are, per bit, the most valuable thing it sold.
- **Mid down bits.** 10.5 GiB of 3/3 remain in L20–33. Down buys there are worth 2–3×10⁻³ per bit, about half the late up-buy.
- **Nothing to buy back at 2/2.** 3.08 v2 has no 2/2 experts.

Implied price per GiB at the measured exchange rate (`n_price_list.txt`; local only for every late row):

| Move | GiB | Per GiB (Asst KL) |
|---|---:|---:|
| Late up 3→4, all 3/3 experts, L42–62 | 19.6 | −0.00023 |
| Late up 3→4, hottest 96 | 7.15 | −0.00039 |
| Late up 3→4, hottest 32 | 2.25 | −0.00062 |
| Late down 3→4, all | 19.7 | −0.00013 |
| Mid down 3→4, all | 10.5 | −0.00013 |
| *Compare:* early cold-96 down sell | 3.75 | +0.00007 |
| *Compare:* 3.08 v2's own late up-sells, priced the same way | 8.68 | +0.00017 |
| *Nearest real splice:* 1A L40 4/4 vs 3/3 (both projections) | 2.0 | −0.00010 |

**Hot-targeting is the least certain part.** The hottest-32/96 rows assume within-layer traffic targeting transfers end-to-end. At L40 it was not resolvable (§4). Use the all-expert row as the base case.

### 3.3 Router overlap: no layer flags a buy-back (`e_router.txt`)

`router_ceiling_19layers.json` `base_ov` is measured on a held-out 8-of-36-group subset. Comparing it with 3.08 v2's all-token overlap makes 3.08 v2 look *worse* at L24–L63; for example, L40 reads 0.7901 vs 0.7964. That comparison is invalid.

I recomputed 3.25's all-token overlap from the saved shipped-3.25 dev captures at 29 layers:

| | L1 | L3 | L7 | L10 | L19 | L24 | L28 | L33 | L39 | L40 | L48 | L52 | L56 | L60 | L63 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.25 | .9962 | .9839 | .9691 | .9614 | .9396 | .8825 | .8381 | .7942 | .7802 | .7819 | .7436 | .7156 | .7082 | .7420 | .7657 |
| 3.08 v2 | .9961 | .9885 | .9769 | .9682 | .9458 | .8906 | .8474 | .8040 | .7893 | .7901 | .7524 | .7250 | .7177 | .7504 | .7731 |
| Δ | −.0001 | +.0045 | **+.0078** | +.0068 | +.0062 | +.0081 | +.0093 | +.0097 | +.0091 | +.0082 | +.0088 | +.0094 | +.0095 | +.0084 | +.0074 |

- **3.08 v2 is ahead at 28 of 29 layers** (L1 is a tie).
- **The +0.008 lead is built in L1–7, where widths are identical** except L07 down. It is a pipeline effect, not an allocation effect.
- **No layer opens a gap.** The largest losses of ground between measured layers are −0.0010 to −0.0012 (L27→L28, L39→L40, L58→L60, L7→L10). They occur at layers that sold bits and at layers that didn't, and they come with no CI because 3.08 v2's per-token routes weren't saved.

### 3.4 The 3.08 v2 "domain gaps" are single sessions (`h_308_gaps.txt`)

| Gap (robust unless noted) | As reported | Driver | Without that session |
|---|---|---|---|
| Tool 4K–8K | ×1.19, +0.00034 [−0.00041, +0.00095] | dask pr_8501 (144% of the delta) | **×0.91**, −0.00017 [−0.00041, +0.00006] |
| Tool all | ×1.05 | dask pr_8501 | **×0.95** |
| agentic_coding tool (full) | ×1.24 | dask pr_8501: ×3.16 tool, ×1.67 Asst | **×0.93** |
| omp Asst (full) | ×1.17 | omp-fix-storage (heavy) and omp-fix-power. The other two omp sessions improved ×0.55 and ×0.74. | ×1.04 |
| embedded Asst (full) | ×1.14 | Only 2 sessions and 424 tokens (×1.20 and ×1.07) | — |
| Tool 2K–4K | ×1.14, +0.00029 [−0.00006, +0.00047] | agentic-tool_use-a6b294bc (81%) | ×1.09 |

**Session sign tests** (3.08 v2 better / total): Asst 24/38, non-tool 27/38, Asst 4K–8K 13/16. Tool is 12/24, a coin flip.

**By position band (robust):** 3.08 v2's Asst gain is spread across 513–8K. Non-tool 4K–8K is ×0.82 (significant) and Asst 2K–4K ×0.91 (significant).

**Hawk should look at dask pr_8501 directly.** It is one concrete session where 3.08 v2 is 3× worse on tool tokens. Nothing in the aggregate data localizes it.

---

## 4. Q3: per-expert targeting vs layer-level moves (`f_spread_signals.txt`, `j_within_layer_transfer.txt`, `l_hot_overlap.txt`)

**Spread inside a layer.** Per-bit difficulty spreads moderately:

| | p90 / median | p25 / median | sd(log) |
|---|---|---|---|
| L1–15 | ×2.5–3.0 | ×0.56 | 1.1–1.4 |
| L16–31 | ×1.5–1.9 | ×0.74 | 0.7–1.0 |
| L32–63 | ×1.5–1.7 | ×0.71–0.76 | 0.4–0.55 |

Traffic spreads more: p90 / median is ×2.5 and p10 / median ×0.32. The coldest 96 hold 13.6% of layer traffic and the hottest 32 hold 35.6%.

**Variance decomposition.** Var(log traffic-weighted cost) = 3.00:

| Source | Variance | Share |
|---|---:|---:|
| Layer × move | 1.33 | 44% |
| Traffic | ≈1.12 | 37% |
| Per-expert difficulty | ≈0.56 | 19% |

Locally, picking the cheapest 25% of experts by traffic alone costs ×1.4–2.8 the oracle; random picks cost ×4.8–14.

**Which per-expert signals predict measured difficulty** (mean within-layer Spearman, 95% CI):

| Signal | Up | Down | Verdict |
|---|---|---|---|
| **Hawk's proxy error at his width** (`quantization_report.json`) | +0.03 [−0.25, +0.30] | **+0.42 [+0.26, +0.57]** | **Transfers (down only)** |
| Hawk's relative weight error | −0.16 | +0.25 [+0.11, +0.39] | Weak (down) |
| Traffic (our fit gate²) | −0.19 [−0.30, −0.07] | −0.13 [−0.24, −0.02] | Weak: hot experts are slightly easier |
| Tool share | −0.17 | −0.13 | Weak |
| Hawk's routing counts | −0.06 | −0.04 | No |
| Output energy per hit | −0.09 | −0.01 | No |
| *Stability:* same expert, up vs down multiplier | +0.73 | | |
| *Stability:* same expert, E(2/2) vs E(3/3) | +0.99 | | Measure once, any width |

**End-to-end transfer is the problem.** The 1A L40 arms are an equal-byte natural experiment in within-layer targeting:

- **Local prediction:** traffic-weighted local error says the 64-bucket arm should cost 38% less than uniform 3/3.
- **Measured:** all five arms land between +0.00016 and +0.00024, inside one CI width of each other (`j_`). The 64-bucket arm is 17% below uniform, not 38%, and the difference is not significant.
- **Earlier per-expert signals also failed:**
  - The tool-response pick (1B C vs B) is flat.
  - The Stage 4 tool sweep recalled below chance (Wave 3 review).
  - L40 e155 was flat end-to-end.

The honest reading: within-layer effects are about 0.0001 KL, below what this panel resolves. Layer-level moves of 1–2 GiB produce 0.0002–0.0006, which it does resolve.

**"Hot" depends on the corpus.** Top-32 overlap between Hawk's routing counts and our gate² shares is only 0.29–0.37 (random = 0.125). Our equal and community mixes overlap 0.76–0.79, and ours vs the dev panel 0.54–0.62. In L16–63, Hawk's 370 widened experts cover 4.9–7.5% of *our* layer traffic; our own hottest 32 cover 32–38%. Any hot-targeted buy should use a union of corpora.

**Verdict.**

- Choose layer and orientation first. That is where the measurable gains are.
- Target within a layer by traffic, defined across corpora.
- Use Hawk's own down-proxy as the tie-breaker. It is the only per-expert difficulty signal that tested positive, and Hawk already computes it.
- Do not pick individual experts by tool-response, residual-direction or a single corpus's 4K–8K routing.

---

## 5. Q4: propagation-aware RunPod validation ladder

All three tests use Hawk's own pipeline and calibration rows. Score against exact BF16 on source groups that none of our selection has touched (not our 38-session dev panel). Report paired group-bootstrap CIs for:

- full and heavy-session-excluded Asst
- non-tool
- tool
- tool 4K–8K
- per-layer top-8 router overlap vs BF16 (save the per-token routes this time)

### Test 1: targeted lead check (splices on 3.08 v2; one streamed forward per arm)

Background: 3.08 v2 exactly. New widths are encoded with his per-layer encoder on his calibration rows. Nothing downstream is re-calibrated.

| Arm | Change vs 3.08 v2 | GiB | Expected (local × 0.04–0.06) |
|---|---|---:|---|
| T0 | none | 0 | — |
| **T1 control** | re-encode the T2 layers *at identical widths* with a different calibration-row subset or seed | 0 | the noise floor (was ±0.0003 at two layers) |
| **T2 late up-buy** | up 3→4 on the 64 hottest per layer (corpus union), the 15 3/3 layers in L47–62, widened experts untouched | +3.55 | −0.0008 (all-expert rate) … −0.0020 (if hot-targeting transfers) |
| **T3 late down-buy** | down 3→4 on the same experts, byte-equal | +3.64 | −0.0005 … −0.0011 |
| **T4 early sell** | down 3→2 on the coldest 96 per layer, L1–8, L13, L14 | −3.75 | +0.0002 … +0.0003 |
| **T5 swap** | T2 + T4 (−0.2 GiB net) | −0.20 | −0.0005 … −0.0018 |

**Go rules, fixed before running:**

- **H1 (orientation):** T2 − T0 ≤ −0.0003 robust Asst with the CI excluding 0, *and* T2 < T3.
- **H2 (early sell):** T4 − T0 within the T1 noise band.
- **Swap:** T5 − T0 < 0 significantly.

If H1 fails, the late-up lead is dead and Test 3 drops to sells only. This is the first late-layer (L42–62) measurement anyone has; every late price above is local.

### Test 2: early-sell budget under sequential calibration

Re-run his sequential driver **from L1**. Widths are 3.08 v2's except for the early sells. Every downstream layer is calibrated on the sold upstream.

| Arm | Early sells | GiB |
|---|---|---:|
| S0 | none: **a 3.08 v2 rebuild with a new seed** (the true noise floor of a full build) | 0 |
| S64 / S96 / S128 | down 3→2, coldest 64 / 96 / 128, L1–8, 13, 14 | 2.5 / 3.75 / 5.0 |
| S128+U | S128 + up 3→2, coldest 128, L9–12, 15–18, 20 | 9.5 |

**Cheap gate.** Stop each arm after L32. Compare router overlap and per-layer error vs BF16 with S0 at L10, L21 and L32 (his `diag_tail.py` / `flip_route.py`). Continue to L63 only for arms within 0.002 overlap of S0 at L32.

**Budget** = the largest arm with Asst within +0.0002 of S0 and router overlap at L32, L48 and L63 within −0.002 of S0.

**Prior from E5** (no re-calibration): from L24 on, cold 96 leaves overlap unchanged, while cold 128 costs 0.002–0.003. So the budget probably breaks between 96 and 128 per layer. S128+U is the only arm testing the never-spliced up sells.

### Test 3: full calibrated build comparison

**3.08-BS (385 GiB, byte-neutral against 3.08 v2):**

1. **Sell** the Test 2 budget: default 3.75 GiB (S96), or 9.5 GiB if S128+U passes.
2. **Buy** the same GiB as up 3→4 in L48–62 (then L42–47), hottest by corpus-union traffic. Skip experts Hawk already widened. Use his down-proxy only to order ties.
3. **Keep** everything else identical: calibration rows, head, embeddings, attention.

Compare **3.08-BS vs 3.08 v2 vs S0** (the new-seed 3.08 v2 rebuild). A win must beat S0's distance from 3.08 v2, not just 3.08 v2.

**Optional ~2.90 build (365.4 GiB, −19.6 GiB from 3.08 v2).**

| Step | GiB | Implied Asst |
|---|---:|---|
| Early down cold 128 | 5.0 | +0.0003 … +0.0005 |
| Up 3→2, all 256, L9–12, 15–18, 20 | 9.0 | +0.0009 … +0.0013 |
| Late 4/4 layers L35, 36, 38, 40 → down 4→3 | 4.0 | +0.0004 … +0.0006 |
| Coldest ~82 per layer of L19, 22, 23, 31, 34 → down 4→3 | 1.6 | small |

The whole recipe avoids late 3→2 cuts and cold 2/2 buckets. Expect roughly **+0.0016 to +0.0024 robust Asst over 3.08 v2** (0.0082). That is 0.0098–0.0106, or 10–19% worse than 3.25 (0.0089). The 9 GiB up-sell step is local-only, so this estimate is soft. Build it only if the hybrid 4x96 GiB EP4+CPU target needs the bytes.

**Target notes:**

- **Pure-VRAM:** 3.08-BS is the relevant build; total bytes are the constraint.
- **Hybrid 4x96 GiB EP4+CPU:** the early cold sells mostly shrink CPU-resident bytes, which helps decode speed. The late hot up-buys land on GPU-resident experts, so check VRAM headroom before choosing 3.08-BS for this target.

---

## 6. What to tell Hawk, and what not to

**Say:**

- Measured per-bit costs flip orientation with depth:
  - L1–15: up costs ×0.12 of down.
  - L16–31: ×0.60.
  - L32–63: ×1.5–1.7.
  - His survey agrees (ρ = +0.86).
- Early cold-96 down sells are splice-tested at ≈0 KL on a fixed background (pseudo-BF16 reference; true BF16 rescore pending).
- His 3.08 v2 beats 3.25 on router fidelity at every compared layer from L2 on. Its apparent tool and domain gaps come from single sessions or, for embedded, a two-session sample.
- His down-proxy predicts our measured per-expert difficulty.

**Don't say:**

- Anything about L42–62 buys beyond "local measurements and his survey both favour up there; untested end-to-end".
- That 3.08 v2's late up-sells "cost" a specific amount. The 0.0012–0.0018 figure in `n_price_list.txt` is an accounting identity, priced on a 3.25 background without his sequential calibration.
- That per-expert picks beyond traffic help end-to-end.
- That L26 is a trap.

## 7. Reproduction

From `runs/claude-buy-sell/` (or against `data/buy-sell-map/`), run `python <script>`:

| Script | What it does |
|---|---|
| `common.py` | Loaders |
| `inventory.py` | 364-expert coverage |
| `a_width_map.py` | 3.08 v2 vs 3.25 |
| `b_index_check.py` | Expert-index sanity check |
| `c_local_moves.py` | Per-bit moves → `local_moves.csv`, `per_layer_moves.json` |
| `d_splices.py` | Splice prices and estimator check → `splice_prices.json` |
| `e_router.py` | All-token router overlap; reads `cache/` captures |
| `f_spread_signals.py` | Spread and signals |
| `g_depth_crosscheck.py` | Survey cross-check |
| `h_308_gaps.py` | 3.08 v2 gaps |
| `i_inventory_308.py`, `n_price_list.py` | GiB inventory and price list |
| `j_within_layer_transfer.py` | L40 transfer test |
| `k_exchange.py` | Exchange rates |
| `l_hot_overlap.py` | Corpus dependence of "hot" |
| `m_print_splices.py` | Compact splice table |
| `o_depth_noise.py` | Depth-a probe check |
