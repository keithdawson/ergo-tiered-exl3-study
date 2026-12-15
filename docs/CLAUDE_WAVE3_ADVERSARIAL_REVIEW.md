# Claude: Wave 3 Adversarial Review (GPU Stages 1A–4 + v2 CPU Manifest Bake)

**Date:** 2026-12-15 · **Reviewer:** Claude
**Scope:** `docs/WAVE3_TRUE_BF16_AND_PRODUCTION_REPORT.md`, `runs/gemini-bf16-rescore/*`, `runs/gemini-spotchecks/*`, `runs/gemini-midlayer-l24-l28/*`, `runs/gemini-broad-tool-sweep/*`, `tools/gemini_v2_manifest_bake.py`, `runs/v2-manifests/*`
**Method:** Everything was recomputed on CPU from saved artifacts: per-session × band × flag `metrics_bf16.npy`, per-expert metric JSONs, routing npz files, manifests, and error models. I ran no GPU jobs and did not read or write `ergo_calib_corpus/v2/eval`.
**Reproduction:** `runs/claude-wave3-review/` holds the scripts and their captured `.txt` outputs. `refit_v21.py` rebuilds the v2.1 models into `runs/claude-wave3-review/v21/`.

---

## Bottom line

| # | Question | Verdict |
|---|---|---|
| 1 | Did the Stage 2 margin experts bias the v2 error model? | **Yes, but mostly through noise, not direction.** Margin experts are cold-skewed and, if anything, slightly *harder* than layer medians. What actually breaks things is that n = 2–8 per layer can't pin a layer median when expert spread is this wide. Only **L26** is outside its own 95% CI. The L10 drop to 0.71 comes from **L11** (6 experts, one at ×0.09) turning into a fit node. **Use margin experts as individually measured experts only (v2.1).** That restores L10 to 0.815 / 0.847. |
| 2 | Are the splice "wins" real? | **Mostly not.** One session (`omp-fix-storage-v2-0`: 156 tool tokens, 1% of tool tokens) carries 21–27% of all tool-KL mass. The 184-token `tool/1-512` band carries another ~24%. Under an arm-blind exclusion of the 4 heavy sessions, three things go non-significant: 1B "demoted beats native", 1B "B beats A", and the Stage 3 flip43 win. **Stage 1A's `uniform_33` edge holds only in tool 4097–8192** (vs tb96 and asym43). |
| 3 | Is the Stage 4 floor well calibrated? | **No.** n_eff ≈ 106 rows, with 19 swe_smith repos carrying 86% of the weight. The floor is a point estimate with no UCB, and the per-row data needed for one wasn't saved. **Tool-specialist recall is below chance** (7/35 at top-32 vs 12.5 expected). The floor protected **none** of the 35 stealth tool experts beyond what v1 already did. Work recall (82/90) is real. |
| 4 | Ship v2, v2.1, or v1+v2? | **None of those as stated.** Under every model that didn't produce it, every v2 manifest is equal or worse than its v1 counterpart at equal size. `v1_vs_v2_comparison.csv` is circular because it scores everything with v2's own model. Send Hawk **v1** (details in §4). A v2.x is only worth building after three fixes. Reverting the margin refits alone is necessary but not sufficient. |
| 5 | Hawk handoff | See §5. Highest-leverage experiment: **one full-model, equal-bandwidth A/B against his own 3.08 v2.** |

---

## 0. Cross-cutting problems that affect every splice claim (1A, 1B, 3)

**0.1 Tool KL is extremely heavy-tailed.** The panel is the same in all three stages: 38 sessions, 36 source groups, but only **24 sessions / 22 groups contain tool tokens** (16,044 tokens total).

| Tool band | Tokens | Sessions | Shipped KL(BF16) per token | Share of tool-KL mass |
|---|---:|---:|---:|---:|
| 1–512 | 184 | 4 | 0.1236 | ~24% |
| 513–2048 | 2,451 | 21 | 0.0174 | ~46% |
| 2049–4096 | 4,352 | 13 | 0.0025 | ~12% |
| 4097–8192 | 9,057 | 14 | 0.0019 | ~18% |

`omp-fix-storage-v2-0` alone has 156 tool tokens in 513–2048 at KL ≈ 0.12–0.16 per token. That's ≈21–27× the panel mean, and **21% (shipped) to 27% (fresh_native) of all tool-KL mass**. Across Stage 1B arms its KL swings 3× (0.056 → 0.162) while its NLL stays at 0.441–0.446. The swing sits on near-tie tokens; it isn't a fidelity change.

Four sessions each hold more than 10% of *shipped* tool-KL mass, ~60% together: `omp-fix-storage`, `codex-fix-cuda`, `codex-fix-thermistor`, `agentic-tool_use-5d3a1a64`. The "robust" numbers below exclude those four. The rule uses only the shipped profile, so it can't favor any arm. In the interest of full disclosure: I chose it *after* seeing the concentration.

**0.2 Re-encoding at identical widths moves KL as much as the effects being claimed.** Fresh encodes use in-domain fit-corpus Hessians (`runs/gemini-spotchecks/plan.json`: `fit_dir`); shipped encodes use HBP's calibration. `fresh_native − shipped` at the **same** bit widths:

| Stage | Re-encoded | Asst ΔKL (full → robust) | Tool ΔKL 4097–8192 |
|---|---|---|---|
| 1A | L40 (256 experts) | −0.000069 → −0.000056 | +0.000015 |
| 1B | L10 + L40 union (224) | +0.000021 → +0.000014 | +0.000284 → +0.000314 |
| 3 | L24 + L28 | −0.000344 → **−0.000307\*** | +0.000189 → +0.000212 |

The Stage 3 re-encode alone moves **L60 top-8 router overlap to 87.5%**. That's lower than d64 (89.0%) and d96 (88.2%), and about the same as d144 (87.2%). Overlap can't separate demotion from a plain re-encode, so it isn't cascade evidence.

**0.3 Multiplicity.** Each `paired_bf16.json` holds ~10 contrasts × 10 scopes × 6 metrics ≈ 600 CIs. At 95%, ~30 will exclude zero by chance. The CIs are session-group bootstraps only and **don't include encode-seed variance** (§0.2). Treat any single starred cell as a hypothesis.

---

## 1. Selection bias: Stage 2 → v2 error model

**What the bake does.** `_patch_measured_table_28layers()` labels all 78 Stage 2 experts `"pilot"`. So `stage_model()`:
- (a) makes L02, L11, L21, L26, L27, L33, L41, L53, L58, L61 new **fit layers** with medians over 2–8 experts each;
- (b) **pools margin experts into the stratified medians** of L24, L28, L35, L39, L60. The stratified pilot never measured 3/4 in L35/L39/L60, 4/3 in L35/L60, or 4/4 in L39, so **those v2 pair medians come only from 2–4 margin experts**. That's the pair set that drives the e43/e34 asymmetry.

**1.1 Margin experts are cold-skewed** (`selection_bias.txt` §A). Pooled exposure percentile has median 0.29, and 86% sit in the coldest half (L33–L61 at 0.04–0.33). The stratified layers show a mild exposure–error gradient: coldest quartile ×1.15, hottest ×0.93, and the margin-like band [0.15, 0.55) ×1.03.

**1.2 Direct test in the 5 overlap layers** (margin vs stratified experts in the *same* layer):

| Layer | Margin n | Multiplier vs stratified median | Permutation p |
|---|---:|---:|---:|
| L24 | 4 | ×1.20 | 0.53 |
| L28 | 4 | ×1.38 | 0.11 |
| L35 | 2 | ×1.06 | 0.84 |
| L39 | 4 | ×1.14 | 0.51 |
| L60 | 4 | ×1.01 | 0.98 |
| **Pooled** | 18 | **×1.20** (95% CI ×0.89–×1.47) | — |

If anything, the bias makes margin layers look *harder* (more pessimistic). It doesn't explain "L02 2× easier".

**1.3 The real problem is sampling noise.** Within-layer log-sd of expert multipliers is 0.63 typical, and 1.0–1.5 in early layers. Here are the bootstrap 95% CIs of each new layer's median 2/2 RMS against v1's interpolated prediction:

| Layer | n | Own sd(log E₂₂) | 95% CI of median 2/2 RMS | v1 prediction | Outside CI? |
|---|---:|---:|---|---:|---|
| L02 | 8 | 1.14 | [0.038, 0.161] | 0.1295 | no (the "+40%" claim isn't established) |
| L11 | 6 | **1.95** | [0.023, 0.162] | 0.1103 | no |
| L21 | 6 | 0.55 | [0.096, 0.187] | 0.1656 | no |
| **L26** | 6 | 0.17 | **[0.208, 0.251]** | 0.1824 | **yes: under-predicted** |
| L27 | 6 | 0.73 | [0.116, 0.244] | 0.1866 | no |
| L33 | 6 | 0.37 | [0.142, 0.216] | 0.2008 | no |
| L41 | 6 | 0.57 | [0.131, 0.239] | 0.1746 | no |
| L53 | 2 | 0.32 | n=2 (not meaningful) | 0.2079 | — |
| L58 | 6 | 0.23 | [0.187, 0.231] | 0.2089 | no |
| L61 | 6 | 0.45 | [0.146, 0.237] | 0.1591 | no (the "−18%" claim isn't established) |

L26 stays under-predicted even after dividing out the ×1.2 selection effect (~0.21 vs 0.18).

**1.4 Why L10 dropped.** L11 becomes a fit node one layer away from L10, so L10's log-interpolation takes ¾ of its weight from L11. L11's fitted 2/2 RMS is 0.101, against v1's interpolated 0.110. That moves L10 from 0.0946 to 0.0886 RMS, which is −12% in E and exactly the 0.815 → 0.714 drop. L11's median is set by 6 experts with sd 1.95, one of them (e081) at ×0.09.

One more caveat: **the L10 "held-out" set is itself cold-selected.** The 160 L10 union experts are Exp3/Hawk demotion candidates (median percentile 0.31, 80% in the coldest half). So v1's 0.81 ratio is partly that same cold bias, and the L10 check can't arbitrate selection bias by itself.

**1.5 v2.1 refit** (`refit_v21.py`). This keeps the 18 stratified layer curves and adds the 78 margin experts as *individually measured* experts: their own E is used directly, but they don't feed layer medians.

| Model | Fit layers | L10 3/3 ratio | L10 2/2 ratio | L40 4/4 | L40 2/2 |
|---|---:|---:|---:|---:|---:|
| v1 | 18 | 0.8475 | 0.8147 | 1.080 | 1.071 |
| v2 (bake) | 28 | **0.7328** | **0.7140** | 1.080 | 1.071 |
| **v2.1** | 18 (+78 experts) | 0.8475 | 0.8147 | 1.080 | 1.071 |
| v2.1b | 19 (+L26) | 0.8475 | 0.8147 | 1.080 | 1.071 |

**Answer:** yes. The 10 margin layers should update **only the measured experts**, and the layer curves should stay on the 18 stratified layers. L26 is the one layer worth adding as a fit node (v2.1b), but give it a proper stratified 16-expert measurement before trusting the curve.

---

## 2. True BF16-teacher splice anomalies

### 2.1 Stage 1B: why do demoted arms score *lower* KL than `fresh_native` while tool NLL rises?

Arm construction is clean (`gemini_teacher_rescore_l10_l40.py`): every arm uses the same fresh encodes for non-demoted union experts and shipped tensors elsewhere. The effect comes from the data.

| Contrast | Asst (full → robust) | Tool all | Tool 513–8192 | Tool 4097–8192 |
|---|---|---|---|---|
| exp3_fix − fresh | −0.000296 → −0.000046 | −0.001024 (NS) → −0.000375 | **−0.001420\*** → −0.000352 (NS) | −0.000262 → −0.000287 (NS) |
| B − fresh | −0.000293 → −0.000034 | −0.001044 (NS) → −0.000362 | **−0.001309\*** → −0.000335 (NS) | −0.000252 → −0.000276 (NS) |
| **B − A** | −0.000144 → −0.000073 | −0.000479 → −0.000276 | **−0.000575\*** → −0.000315 (NS) | **−0.000005 → +0.000012** |
| C − A | −0.000128 → −0.000099 | −0.000322 → −0.000232 | **−0.000554\*** → −0.000262 (NS) | +0.000037 → +0.000061 |
| C − B | +0.000016 → −0.000026 | +0.000157 → +0.000044 | +0.000021 → +0.000052 | +0.000042 → +0.000049 |
| fresh − shipped | +0.000021 → +0.000014 | +0.000070 → +0.000125 | +0.000474 → +0.000050 | +0.000284 → +0.000314 |

- **One session drives demoted < fresh_native.** On tool/all, `omp-fix-storage-v2-0` accounts for **100%** of the exp3_fix − fresh delta: drop it and the delta goes to −0.000001. The tool/all CI already crossed zero, but the report printed 0.004870 vs 0.005894 without one.
- **`fresh_native` is a weak control in long context.** Its fresh L10/L40 encodes run +0.0003 above shipped in tool 4097–8192. Every demoted arm lands about 0.00025 below fresh there and roughly level with shipped (B − shipped is +0.000032 in that band).
- **B vs A by position band.** 1–512 is +0.0078 (n=184, 4 sessions). 513–2048 is **−0.003428\*** (14/19 groups agree, led by the omp sessions). 2049–4096 is −0.000154 (NS). **4097–8192 is −0.000005 (flat).** NLL points the other way: B − A tool/513–8192 is +0.00141, CI [−0.00003, +0.00278].
- **Per domain, B − A on tool 513–8192:** omp **−0.0162** (363 tokens), codex −0.0014 (388), agentic_tool_use −0.0003 (8,218), **agentic_coding −0.000015 (6,891)**. The two agentic domains hold 94% of these tokens and show next to nothing.

**What we can say:** moving 256 MiB from L40 back to L10 (A → B/C) is *directionally* supported in 513–4096, but it isn't significant once the omp/codex heavy sessions are out, and it's absent in 4097–8192. **Don't tell Hawk that B beats A**, and don't call this a confirmation of the depth hypothesis. The defensible version is "consistent with, not proven". C ≈ B holds either way.

### 2.2 Stage 3: is the `mid_d96_flip43` > `mid_d96_native` win real?

| Contrast | Asst (full → robust) | Nontool | Tool all | Tool 4097–8192 |
|---|---|---|---|---|
| d96_flip43 − d96_native | **−0.000358\*** → −0.000065 | −0.000090 → −0.000062 | **−0.000906\*** → −0.000072 | −0.000132 → −0.000150 |
| l28_flip_43 − fresh | +0.000201 → **+0.000216\*** | +0.000164 → +0.000211 | +0.000276 → +0.000229 | +0.000110 → +0.000133 |
| d96_flip43 − fresh | +0.000211 → +0.000226 | **+0.000325\* → +0.000391\*** | −0.000020 → −0.000192 | −0.000044 → −0.000046 |
| d64 / d96 / d144 − fresh (Asst) | +0.00038\* / +0.00057\* / +0.00043\* | robust nontool +0.00050\* / +0.00045\* / +0.00071\* | | |
| d96_flip43 − shipped | −0.000133 (NS) | | −0.000328 (NS) | |

- **It's outlier sessions, specifically `d96_native` drawing badly.** On `codex-fix-cuda` tool 1–512, d96_native scores KL **0.339**; every other arm scores 0.15–0.22. Tool/all isn't monotone (d64 0.005706, **d96 0.006401**, d144 0.005476). 59% of the flip43 tool win comes from the 184 tokens in 1–512, the top 3 sessions carry 94%, and the robust delta is −0.000072.
- **There's no hot-vs-cold interaction.** Robustly, whole-layer `l28_flip_43` **costs** +0.000216\* Asst, and d96_flip43 costs +0.000391\* nontool against fresh. That fits the local proxy, which is lukewarm on L28: 2/4 margin experts and 11/16 stratified favor 4/3.
- **"Beats HBP shipped 3.25" is the re-encode effect** (§0.2: fresh − shipped = −0.000307\* Asst). Against the like-for-like fresh_native, d96_flip43 is worse.
- **Mid-layer demotion isn't free.** 64–144 cold experts per layer in L24+L28 cost a significant +3–6% Asst KL against fresh. There's no cliff from 64 to 144, but robust d144 − d64 is +0.0002, not "flat +0.00005". "Cascade-free" isn't supported by the L60 overlap either (§0.2).

**What we can say:** the zero-byte 3/4 → 4/3 flip is **not** proven end-to-end. The only direct whole-layer test (L28) shows a small, significant cost. The L33–L61 4/3 < 3/4 result is a **local-proxy** fact (35/36 margin experts, 48/48 stratified in L48/L52/L56) that hasn't been tested end-to-end.

### 2.3 Stage 1A: does `uniform_33` beat the bucketed arms cleanly?

| uniform_33 − X | Tool all (full → robust) | Tool 513–8192 | Tool 4097–8192 |
|---|---|---|---|
| three_bucket_96 | **−0.000478\*** → −0.000067 | −0.000133 → −0.000044 | **−0.000097\* → −0.000118\*** |
| two_bucket_128 | **−0.000417\*** → −0.000065 | −0.000179 → −0.000045 | −0.000127 → −0.000157 (NS) |
| asym_43 | **−0.000233\*** → −0.000068 | −0.000108 → −0.000051 | −0.000084 → **−0.000105\*** |
| fresh_44 (vs a 4/4 re-encode) | +0.000120 → +0.000164 | **+0.000152\* → +0.000175\*** | +0.000073 → +0.000075 |

- **The tool/all headline is mostly heavy-tail.** The 184 tokens in 1–512 supply 54–72% of the three tool/all deltas. Arm-blind exclusion shrinks them by 71–86%, to −0.00007 (NS) against all three bucketed arms.
- **It survives in 4097–8192** against tb96 and asym43, and keeps the same sign in **every** tool domain (agentic_coding −0.000085, agentic_tool_use −0.000028, codex −0.000515, omp −0.003). It isn't one session: the top session holds 36%. But only 8/14 sessions agree, and dropping the top 3 contributors leaves −0.000023. So it's real, small, and directional.
- **"Matches shipped 4/4" compares against the wrong reference.** Against fresh_44, uniform_33 is significantly worse: +0.000207\* Asst and +0.000175\* tool 513–8192. That's ~2% KL for 2 GiB saved.

**What we can say:** "At equal bytes in late layers, don't fund 4/4 upgrades by sending 96–128 experts to 2/2; uniform 3/3 is at least as good." That holds. The extension to "keep a 3/3 floor in all of L32–63" is a rule we extrapolated from one layer.

---

## 3. Stage 4 broad tool-call floor (`agentic_broad_floor_v2.npz`)

| Check | Finding |
|---|---|
| Effective sample | `sw_all` is a token-weighted pool. Kish n_eff ≈ **106 of 455 rows**, and the 19 swe_smith rows (13.7k tokens each) carry **86% of Σw²**. Only swe_smith rows exceed 4,096 tokens, so `long_ctx_4k_16k` is ~100% swe_smith, and `code_diff_bash` / `error_recovery` lean the same way. |
| Calibration | `work = max(v1 agentic 95% UCB, sw_all point)` and `tool = max(sw_tool_body, 0.5·sw_tool_pool)`. Both are raw single-pass point estimates with no resampling. Per-row gate² wasn't saved (only `(63,7,256)` aggregates plus `max_sess_g2`), so **a UCB can't be computed after the fact** without a re-sweep. |
| Slice semantics | `sw_tool_pool` sums *overlapping* slices, so one token can count up to 4×, and it includes long-context and code prose that isn't tool-call text. It drives 8% of tool-floor entries. |
| Magnitude | The floor raises decision exposure for **35% of experts on tool** (median ×1.39, p90 ×2.36) and 19% on work (median ×1.23). Per-layer total tool weight rises 8–17%, which shifts the objective's tool:work balance about +5%. That's a broad reprice, not a targeted guard. |
| Recall vs chance | The union of 8 top-k lists covers **36% (k=32) / 59% (k=64)** of each layer. Tool: **7/35 vs 12.5 by chance** (top-32), **16/35 vs 20.6** (top-64), and `tool_body_json` alone gets **0/35**. Work: 82/90 vs 32.3 and 87/90 vs 53.4, which is real. |
| Did it protect anything? | Stealth *tool* experts at 2/2: 4x96 GiB EP4+CPU 9 (v1 community) → 10 (v2 community), 8 → 8 (equal); 2.90 guard 8 → 10; 3.08 guard 3 → 5. **No improvement, slightly worse.** |
| L40 e155 | **4/4 in every v1 and v2 manifest.** The v2 tool floor gives it 0.00027, *below* a uniform share (0.0039). What protects it is v1's measured-expert dev-exposure rule (xd_tool 0.0212). |

**What we can say:** keep the *work* component if you like (above-chance recall, and it's the same type of quantity as v1's work exposure). **Drop the tool floor.** If you want it back, rebuild it from a per-row-saved re-sweep with a source-stratified bootstrap UCB, and cap any single source at ≤25% of weight. That needs GPU, so it's not for this round.

---

## 4. v1 vs v2 manifests

**4.1 The comparison CSV is circular.** `export_and_verify()` scores both v1 and v2 manifests with **v2's** `deq`/`dco`. That flatters v2 builds by ≈0.01–0.02 per index and penalizes v1 builds by ≈0.005–0.01. Cross-scored (`cross_scored.csv`), with the v1 and v2.1 models as neutral referees:

**Pure-VRAM 3.08 class (Hawk).** v2.1 model; lower is better; native 3.25 = 1.000.

| Build | Routed GiB | Routed MiB/tok | work_comm | tool_fit | work_dev | tool_dev | cvar_dev |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hawk 3.08 v2 (reference) | 385.00 | 12,409.6 | 1.2056 | 1.1982 | 1.2042 | 1.2048 | 0.2165 |
| **v1_equal `pure_vram_3pair_308_sm_agentic_guard`** | 379.43 | 12,408.2 | **0.9596** | **0.9131** | **0.9220** | **0.9426** | **0.0090** |
| v1_comm `pure_vram_3pair_308_sm_agentic_guard` | 377.92 | 12,415.7 | 0.9837 | 0.9465 | 0.9558 | 0.9691 | 0.0275 |
| v2 `pure_vram_3pair_308_sm_broad_guard_v2` | 377.61 | 12,418.6 | 1.0084 | 0.9603 | 0.9700 | 0.9812 | 0.0431 |
| v2 `pure_vram_3pair_308_sm_v2` | 382.62 | 12,418.4 | 0.9736 | 1.0108 | 1.0362 | 1.0166 | 0.0861 |
| v2 `pure_vram_3pair_308_exact385_broad_guard_v2` | 385.00 | **13,349.5 (+7.6%)** | 0.7526 | 0.6797 | 0.7237 | 0.7316 | −0.1155 |

v1_equal's 3.08 guard build beats v2's 3.08 guard build on **every** column, **including when both are scored with v2's own model** (0.9666 / 0.9202 / 0.9285 / 0.9501 / 0.0166 vs 0.9923 / 0.9447 / 0.9535 / 0.9647 / 0.0261).

**4x96 GiB EP4+CPU (67 ↔ 76 GiB/GPU).** v2.1 model.

| Build | GiB | work_comm | tool_fit | work_dev | tool_dev | cvar_dev | C1T9 / C8T9 @67 (ms) |
|---|---:|---:|---:|---:|---:|---:|---|
| **v1_comm** | 381.07 | **0.9650** | **0.8700** | **0.9488** | **0.9352** | 0.1185 | 15.54 / 70.97 |
| v2_comm | 381.43 | 1.0196 | 0.9198 | 0.9781 | 0.9719 | 0.1144 | 15.65 / 72.07 |
| v1_equal | 381.74 | 1.0015 | 0.9295 | 1.0051 | 0.9899 | 0.1498 | 15.64 / 72.75 |
| v2_equal | 382.39 | 1.0311 | 0.9678 | 1.0327 | 1.0159 | 0.1580 | 15.63 / 72.55 |

**2.90 class:** v1_comm guard is 1.0240 / 0.9653 / 1.0000 / 1.0077 / 0.1252; v2 broad guard is 1.0542 / 0.9934 / 1.0257 / 1.0334 / 0.1487.

**4.2 Where v1 → v2 bytes moved.** Margin-layer refits are a *small* part of it: −0.67 to +0.09 GiB net across the 10 layers (excluding exact385), with L53 at −0.3 to −0.5 GiB on the strength of **2 experts**, and L61 / L26 at +0.2 to +0.5 GiB. The bulk is **L16–31 at −1.1 GiB and L32–63 at +1.7 GiB**, which is the trust-band change.

**4.3 Problems in the bake** (`tools/gemini_v2_manifest_bake.py`):
1. **The trust band caps the wrong quantity.** `V2_TRUST_BANDS` limits L32–63 to 48 **below-native** experts. Stage 1A's winner is `uniform_33`, which is **256 below native**. What Stage 1A actually showed is that **2/2** demotions of 96–128 experts used to fund 4/4 are bad. 64 at 2/2 was NS. v1 4x96 GiB EP4+CPU was already at ≤44 late 2/2 and the v1 3.08 builds at ≤19. Together with the floor, v2's constraints cost 3–6% of predicted index (4x96 GiB EP4+CPU community under v2.1) for no evidence-backed gain. **Fix: cap late-layer 2/2 at ≤48–64 and leave 3/3 demotions alone.**
2. **The band is overridden in the Pure-VRAM builds anyway.** `extend_envelope(hbp_v2)` makes nearly every late expert eligible down to Hawk's width. v2 3.08 builds have up to **245** below-native experts per late layer, with 9–11 layers over 48. The 2.90 broad-guard build has 54 in 2 layers. That makes the `wave3_upgrades` string in all 7 manifests false for 4 of them.
3. **Other inaccurate claims embedded in the manifests:** "16/35 tool recall" (below chance, §3), and "Stage 3 verified … L27–63 4/3 > 3/4 asymmetry" (not verified end-to-end, §2.2).
4. **`exact385` isn't speed-matched.** It reads 7.6% more routed bytes per token than Hawk's 3.08 v2 at the same 385 GiB. Its big index gain mostly comes from those bytes. It's robust to the model choice (v1 vs v2.1 differ by <0.002), but it's a different operating point, not a like-for-like competitor.
5. **Each manifest's `predicted` block is self-scored** on the v2 model, so it reads ~0.01–0.02 optimistic.
6. No plumbing bugs found. `cp.damage` is rebound per call; `rd.TRUST_BANDS`, `rd.CACHE` and model paths are explicit. Elastic and VRAM solves use the intended model and floor; SHA256, totals, nesting and menu checks all pass.

**4.4 Verdict: what to send.**
- **Don't send v2 as-is.**
- **Don't send v1 + v2 side by side.** v2 loses under every non-circular scoring, so giving Hawk a build we expect to lose just costs his GPU time.
- **Send v1:**
  - **Primary:** `runs/claude-prod-prep/manifests/pure_vram_3pair_308_sm_agentic_guard.json` (v1 equal mix). It's best under all four models, speed-matched to his 3.08 v2 (12,408 vs 12,410 MiB/token), 5.6 GiB smaller, and has late 2/2 ≤19.
  - **Optional second:** the v2 `exact385`, explicitly labeled *"size-matched to your 3.08 v2, +7.6% routed MiB/token, experimental"*.
- **4x96 GiB EP4+CPU:** stay on **v1 community** 4x96 GiB EP4+CPU.
- **If you want a v2.x**, re-solve with all three changes together:
  - (i) v2.1 model: margin experts as individual experts, optionally L26 as a fit node;
  - (ii) late-layer rule on **2/2 count**, not below-native;
  - (iii) no tool floor, and fixed `wave3_upgrades` text. Then compare against v1 under the v1 and v2.1 models, never the build's own.

---

## 5. Hawk handoff checklist

**(a) Claims that are solid now** (directly measured, survive the robustness checks, don't depend on the model):
- All four GPU stages are deterministic (`repeat` = `shipped` to 6 decimals in every stage). The reference is a true full-model BF16 forward (BF16 final hidden plus BF16 head), so the KL needs no quantized proxy teacher.
- **Late layers at equal bytes:** sending 96 of L40's experts to 2/2 to fund 4/4 upgrades is *no better* than uniform 3/3, and it's significantly worse on long-context (4097–8192) tool tokens. The sign is the same in every tool domain.
- **Mid-layer demotion has a real but smooth cost.** 64–144 cold experts per layer in L24+L28 cost +3–6% Asst KL against a like-for-like re-encode, with no cliff in that range.
- **The local per-expert measurements stand** (364 experts, single fresh encode each). Measured harder than our curves predict: L39 e183, L26 e250, and **L26 as a layer**. Measured easier: L28 e252, L33 e083, L53 e100.
- **On local error, 4/3 beats 3/4** for nearly every measured expert from L33 to L61 (35/36 margin, 48/48 stratified).
- **L40 e155 is a dev-panel quirk.** It ranks 186–250/256 in every slice of a fresh 662k-token sweep, and keeping it at 4/4 vs demoting it is flat end-to-end (C − B = +0.000021, CI [−0.00008, +0.00010]).
- **The work-side broad-sweep recall is real:** 82/90 dev stealth work experts at top-32 vs 32 by chance.
- **Every manifest passes structural verification.** The speed-matched builds read ≤ his 3.08 v2's routed MiB/token.

**(b) Caveats to state upfront:**
1. Whole-model numbers are **additive-proxy predictions** with no router-cascade term. **No full 63-layer build has been measured end-to-end.** The claim "our 3.08 ≈ 0.91–1.01× native damage vs your 3.08 v2 ≈ 1.20×" is a prediction.
2. Splices cover **≤2 layers at a time** on **one** 38-session dev panel. Only 24 sessions / 22 groups / 16,044 tokens carry tool calls, and **4 sessions hold ~60% of tool-KL mass**. We report full-panel and heavy-session-excluded numbers side by side.
3. **The re-encode effect is as large as the allocation effects.** Our fresh encodes use in-domain Hessians and differ from your shipped encodes by up to 0.0003 Asst KL at identical widths. "Beats shipped 3.25" claims mix calibration with allocation; our honest comparator is a fresh re-encode at native widths.
4. CIs are session-group bootstraps only (no encode-seed variance), over hundreds of contrasts per stage. **Single starred cells are hypotheses.** In particular, B > A and the 3/4 → 4/3 flip are *not* established end-to-end.
5. 10 of the 28 "measured layers" come from 2–8 cold, margin-selected experts. We use them as individual-expert data only. L26 is the one layer whose curve is clearly off.
6. The Stage 4 tool-specialist recall isn't better than chance, and its floor has no UCB. We aren't relying on it.
7. Exposure weights reflect our agentic/code/embedded/RE-heavy corpus ("community" = 50% agentic, 35% code, 12% knowledge, 3% languages).

**(c) Single highest-leverage RunPod experiment: one full-model, equal-bandwidth A/B against his own 3.08 v2.**
- **Build:** Hawk builds `v1_equal pure_vram_3pair_308_sm_agentic_guard` (379.4 GiB; 12,408 routed MiB/token, the same traffic as his 3.08 v2 at 12,410) with his usual pipeline.
- **Score:** score it and his 3.08 v2 against the true BF16 model: teacher-forced KL, top-1 disagreement and NLL.
  - Use a held-out panel neither side has tuned on (his broad set plus our dev panel).
  - Report per-session distributions and heavy-session-excluded means.
- **Built-in control:** re-encode one layer of his 3.08 v2 with a different calibration seed or subset, to put a number on encode-realization noise.
- **Why this one:** it tests the proxy's central prediction (about 20% less damage at equal bandwidth) in a single run. Every open question (v1 vs v2, trust bands, floors) depends on whether the proxy ranks whole-model builds correctly. If the gap doesn't show up end-to-end, nothing else in the manifests should be trusted at whole-model scale.

---

## 6. Errata in `WAVE3_TRUE_BF16_AND_PRODUCTION_REPORT.md` (verified against `paired_bf16.json`)

- **Stage 1B table, `fresh_native` Tool 513–8192:** printed 0.004462; the data says **0.004932**.
- **Stage 1B table, Tool 4K–8K** for shipped / fresh_native / exp3_bal / exp3_fix: printed 0.001786 / 0.002070 / 0.001930 / 0.001808; the data says **0.001874 / 0.002158 / 0.002018 / 0.001896**. Only those 4 rows are offset by −0.000088, which flips the apparent exp3_fix vs hawk_A order.
- **Stage 3 table, Tool 4K–8K:** every row reads 0.000088–0.000089 low. Correct values: shipped 0.001874, fresh 0.002064, l28_flip 0.002173, d64 0.002037, d96 0.002151, d144 0.002192, d96_flip43 0.002020.
- **Stage 3 table, L60 overlap for `shipped`:** printed 88.2%; the data says **87.5%**.
- **Stage 4 "16/35 tool recall":** that's top-64. Top-32 is 7/35, and both are below chance.
- **Stage 1A "uniform_33 matches shipped 4/4":** true against shipped, but it's significantly worse than the like-for-like fresh_44.

---

## 7. Notes for the next reviewer (Codex)

- **Not checked:**
  - the 4x96 GiB EP4+CPU latency model and EP4 repartition;
  - `cp.layer_entries` / nested-placement correctness in the exported layers;
  - EXL3 metadata;
  - whether Hawk's 3.08 v2 widths parse from `runs/hbp-v2-ref/config.json` exactly as he ships them.
- **Dev-index caveat:** "dev" exposure in the `Damage` indices comes from the same 38-session panel as the splices, and measured experts already use it in decisions. So dev indices aren't a fully independent check (a known v1 design choice).
- **Stage 4 re-sweep:** a source-decomposed floor and a UCB need a re-sweep that saves per-row gate² (GPU). Don't reuse `subslice_routing.npz` for that.
- **Before any v2.x re-solve,** re-run `refit_v21.py`, then score with `cross_scored.csv`-style neutral models.
