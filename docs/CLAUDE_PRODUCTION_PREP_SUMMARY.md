# Production prep: router margins, cold-hot guard, elastic EP4, build manifests

> **Superseded for builds:** the manifests in this folder use the equal 1/38 domain mix. The community-mix
> rebuild (50 agentic / 35 code / 12 knowledge / 3 languages) is in
> [`runs/claude-prod-prep-community/`](../claude-prod-prep-community/SUMMARY.md). The analysis below still applies.

Claude · 14 December 2026 · [`tools/claude_production_prep.py`](../../tools/claude_production_prep.py)

The tool ran on the CPU only, with numpy and no torch, and made no GPU calls. It never opened `ergo_calib_corpus/v2/eval`. Its inputs are:

- Gemini's BF16 teacher router cache: 63 layers on the 136,446-position dev panel.
- The 3.25 pack's `router_bias`.
- Gemini's measured 3.25-vs-teacher top-8 overlap on 19 layers.
- The residence-DP cache and maps.
- The BF16 checkpoint headers.

Everything it writes is in this folder.

## Bottom line

1. **Router margins are thin in every layer, but flips follow depth, not margins.**
   - About 20% of dev tokens have an 8th-vs-9th selection-score margin below 0.002, the BF16 resolution of the cached logits. That holds overall, on tool tokens and on non-tool tokens. The thinnest layers are L1–3 and L43–63.
   - The 3.25 quant's measured top-8 mismatch rises from 0.4% at L1 to 28.6% at L56. It ranks with depth at Spearman 0.97 and with thin-margin fraction at only 0.24, so it is driven by upstream error reaching the router.
   - A calibrated flip model (margins plus fitted router noise per layer) puts the most vulnerable layers at **L48–L61**: each gains about 1.27 pp of mismatch per +10% router noise.
2. **The schedules' extra router flips come from early demotion feeding every later router.**
   - Predicted mean top-8 mismatch rises over native 3.25 (15.4%) by **+1.5 pp for the 4x96 GiB EP4+CPU manifest**, +1.3 to +2.4 pp for the pure-VRAM schedules and +2.5 pp for cap160.
   - The worst layer is L26 or L31, just after the L16–31 demotion band.
   - HawkBearPig v2 is the most router-friendly at +0.6 pp, because it demotes late layers. That points the other way from our error proxy's verdict on v2, and a teacher-KL splice should settle it.
   - The flip numbers are a model, not a measurement.
3. **The 90 fit-cold / dev-hot experts are mostly left alone already, and their cause is now known.**
   - Only 5–27 of the 90 run below native in any schedule, and together they add under 0.1% of dev work error.
   - **The cause is that equal weighting of the 38 fit domains dilutes the agentic domains.** Pooled over the four agentic fit domains, exposure puts 74 of the 90 in their layer's top 32. No domain-max, variance or session rule does better at a usable flag rate.
   - The adopted zero-leak guard is an **agentic deployment-mix exposure floor**, built from fit rows only. No fit-only rule catches the 35 tool experts; the CVaR-90 session guard remains their protection.
4. **The per-cap DP schedules were not an elastic build. The new nested one beats the control at every cap.**
   - Between the independent 67 and 76 GiB schedules, 2,177 experts change width and 511 GPU-resident experts at 67 would have to change.
   - The new build has **one width map**, residence nested 67 ⊂ 68 ⊂ 72 ⊂ 76, and no CPU-to-GPU width mismatches, verified from the manifest JSON alone.
   - Error: work 1.025 / 1.004 and tool 0.929 / 0.989 (fit / dev), against 1.065–1.090 and 1.050–1.073 for the CPU-restored control.
   - Dev step latency is 2–4% below the control at 67–72 GiB and equal at 76 GiB.
5. **Fresh EP4 re-partitioning is neutral.**
   - cap160's anti-affinity map already keeps co-routed GPU pairs on the same rank at 0.222, against 0.247 for random placement; the fresh partition gets 0.221.
   - Layer load imbalance drops from 1.043 to 1.038, but C1T9 and C8T9 move under ±1%.
   - The manifest uses the re-partitioned map with re-optimized widths: 1% better on every error index, latency within ±1% of the cap160-rank version.

## 1. Router margins (BF16 teacher, dev panel)

- **Selection score:** `sigmoid(logit) + router_bias`. The teacher's full-precision top-8 ids are taken as truth, so margin = lowest selected score − highest unselected score.
- **BF16 floor:** recomputing top-8 from the BF16-rounded cache agrees at 98.6–99.5%, so margins under about 0.002 are at the cache's resolution.
- **σ_L:** the router-score noise that reproduces Gemini's measured 3.25 mismatch at the 19 captured layers, interpolated linearly in depth.
- **Sensitivity:** extra mismatch from +10% σ_L, which is +21% upstream error power.

Full table: [`router_margins.csv`](router_margins.csv).

| Layer | Median margin | Margin < 0.002 (all / tool) | σ_L | Predicted 3.25 mismatch | Sensitivity (pp per +10% σ) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0038 | 0.33 / 0.30 | ≈0 | 0.4% measured | 0.00 |
| 10 | 0.0070 | 0.18 / 0.18 | 0.0006 | 3.6% | 0.31 |
| 20 | 0.0088 | 0.16 / 0.16 | 0.0015 | 6.3% | 0.53 |
| 31 | 0.0064 | 0.20 / 0.20 | 0.0045 | 18.9% | 1.19 |
| 40 | 0.0069 | 0.19 / 0.18 | 0.0054 | 20.4% | 1.22 |
| 50 | 0.0053 | 0.24 / 0.26 | 0.0065 | 26.1% | 1.26 |
| 56 | 0.0057 | 0.23 / 0.22 | 0.0084 | 28.6% | 1.25 |
| 60 | 0.0065 | 0.20 / 0.20 | 0.0072 | 24.9% | **1.29** |

**Flip audit.** Each schedule's upstream routed-error power (dev routing × error model) scales each layer's σ, and the model gives the resulting top-8 mismatch. The 10 most vulnerable layers are L48, 49, 51, 52, 53 and 57–61. Full results: [`thin_margin_audit.csv`](thin_margin_audit.csv) and [`thin_margin_layers.csv`](thin_margin_layers.csv).

| Schedule | Δ mismatch, mean over layers | Δ, 10 most vulnerable layers | Worst layer | Upstream error power at L63 |
|---|---:|---:|---|---:|
| **4x96 GiB EP4+CPU elastic manifest (guard)** | **+1.48 pp** | +1.11 pp | L31 +2.76 | 1.11× |
| 4x96 GiB EP4+CPU elastic, no guard | +1.64 | +1.39 | L31 +3.00 | 1.15× |
| 4x96 GiB EP4+CPU DP 3-pair, 67 / 76 GiB (independent) | +1.44 / +1.73 | +1.12 / +1.45 | L31 | 1.10× / 1.15× |
| Pure-VRAM 2.90 SM / with guard | +2.39 / +2.24 | +1.93 / +1.65 | L26 | 1.22× / 1.17× |
| Pure-VRAM 3.08 SM / with guard | +1.53 / +1.31 | +1.11 / +0.72 | L31 / L26 | 1.10× / 1.04× |
| cap160 (reference) | +2.46 | +2.51 | L31 +4.08 | 1.37× |
| HawkBearPig v2 (reference) | +0.59 | +1.13 | L52 +1.31 | 1.19× |

No schedule concentrates its demotions in the thinnest layers: those 10 layers hold 14–16% of demoted routing mass, about their 16% share of layers. What matters is how much error sits upstream of L48–61.

## 2. The 90 fit-cold / dev-hot experts and a zero-leak guard

These are unmeasured experts ranked below 128th in their layer on fit work exposure but in the top 16 on dev. There are 90 on the work slice and 35 on tool. Per-expert status in every schedule: [`coldhot_experts.csv`](coldhot_experts.csv); totals: [`coldhot_summary.json`](coldhot_summary.json).

| Schedule | Work: GPU / CPU | Work: below native | Tool: below native | Dev work error from the 90 |
|---|---|---:|---:|---:|
| 4x96 GiB EP4+CPU DP 67 / 76 | 72 / 18 · 86 / 4 | 8 / 11 (all on GPU) | 11 / 10 | ≈0.00% |
| 4x96 GiB EP4+CPU elastic, guard (manifest), 67 / 76 | 71 / 19 · 85 / 5 | 5 | 11 | −0.51% (upgraded) |
| Pure-VRAM 2.90 SM / with guard | all GPU | 18 / 12 | 11 / 13 | +0.05% / −0.47% |
| Pure-VRAM 3.08 SM / with guard | all GPU | 27 / 12 | 12 / 13 | +0.04% / −0.73% |

Fit-only rules scored on the cold-hot set. Dev was used only to score the rules: [`guard_rules.csv`](guard_rules.csv).

| Rule (fit rows only) | Work caught | Flags / layer | Tool caught |
|---|---:|---:|---:|
| Current equal-domain bootstrap UCB, top 16 | 0 / 90 | 16 | 0 / 35 |
| Domain max over the 38 fit domains, top 16 / top 32 | 0 / 1 | 16 / 32 | 0 |
| Cross-domain CV ≥ 2 and domain max in top 32 | 1 | 17 | 0 |
| Session max in top 8 (fit rows ≥ 2,048 tokens) | 90 | **204** (useless) | 0 |
| Agentic long-session 90th percentile, top 16 | 53 | 16 | 0 |
| **Agentic pooled exposure, top 16 / top 32** | **48 / 74** | 16 / 32 | 0 |

- **The guard.** In the decision objective, work exposure becomes max(current UCB, agentic pooled 95% bootstrap UCB). The agentic exposure comes from fit rows in agentic_coding, agentic_tool_use, codex and omp only: 169 rows from 153 source groups. It is implemented as `Damage(x_floor=...)` in `claude_residence_dp.py`; the default behaviour is unchanged.
- **Its trade.** It costs 2.5–6% on fit equal-domain work error and gains 4–6% on dev work, 1.5–5% on tool (fit and dev) and a smaller tool tail. Dev is not independent here, because it is agentic like the guard.
- **Part of the gap is context length.** In 5 of the 6 layers checked, these experts' fit ranks improve from about 150 to 40–115 past 2,048 tokens. Most of the gap is session content, though: dev sessions come from source groups that are held out of fit.
- **Tool experts stay uncaught.** No fit statistic predicts the 35 tool experts, so the CVaR-90 session guard is what covers them.

## 3. Nested elastic 4x96 GiB EP4+CPU build and fresh EP4 partition

- **Width step:** exact per-layer enumeration of ≤3 GPU pairs under per-rank byte prices at 67 and 76 GiB. One width map serves every cap.
- **Residence step:** `gemini_test2_cpu`'s nested pressure placement. Experts whose pair is outside their layer's GPU menu are pinned to CPU, so every cap uses the same menu.
- **Latency:** priced by bisection so fit-side step latency meets the control's at both 67 and 76 GiB.
- **Tool tail:** the CVaR-90 guard is checked against the strictest control (67 GiB).
- **Fresh partition:**
  1. Deal experts by group (first cap at which an expert is GPU-resident × width pair), balancing each layer's activation load.
  2. Permute rank labels per layer to balance cumulative GiB per rank at every cap.
  3. Make co-activation anti-affinity swaps inside groups, which leaves bytes per rank unchanged at every cap.

Full results: [`elastic_guard.json`](elastic_guard.json) and [`elastic_base.json`](elastic_base.json).

| GiB / GPU | CPU-restored control: work / tool (fit / dev) | Control dev C1T9 / C8T9 ms | **Elastic manifest: dev C1T9 / C8T9 ms** | Promoted into this cap |
|---:|---|---:|---:|---:|
| 67 | 1.065 / 1.069 · 1.050 / 1.067 | 16.08 / 75.33 | **15.64 / 72.75** | (base: 11,439 GPU experts) |
| 68 | 1.068 / 1.072 · 1.052 / 1.070 | 15.69 / 71.69 | **15.32 / 69.18** | 183 experts, 4.02 GiB/GPU |
| 72 | 1.079 / 1.085 · 1.061 / 1.081 | 14.41 / 57.54 | **14.20 / 55.37** | 692 experts, 15.98 GiB/GPU |
| 76 | 1.090 / 1.099 · 1.073 / 1.094 | 13.64 / 47.55 | **13.65 / 47.39** | 668 experts, 16.00 GiB/GPU |

The elastic manifest's error is the same at every cap: work 1.025 / 1.004, tool 0.929 / 0.989, tool CVaR-90 −0.014 / 0.147.

Making one width map serve every cap costs about 4% of work error against the independently solved 67 GiB DP (0.964) and about 2% against the 76 GiB one (0.983), measured without the guard. C2T9 at 76 GiB is 21.84 against 21.77 ms, within modeling noise.

| EP4 rank map (guarded widths) | Co-routed GPU pairs on the same rank (67 / 76 GiB) | Layer load max/mean (67 / 76) | Dev C1T9 @67 / @76 | Dev C8T9 @67 / @76 | Work fit / dev |
|---|---:|---:|---:|---:|---:|
| cap160 anti-affinity map | 0.2224 / 0.2235 | 1.043 / 1.042 | 15.63 / 13.68 | 72.05 / 47.37 | 1.036 / 1.011 |
| fresh partition, same widths | 0.2214 / 0.2233 | 1.038 / 1.035 | 15.63 / 13.68 | 72.32 / 47.45 | 1.036 / 1.011 |
| **fresh partition, re-optimized (manifest)** | 0.2214 / 0.2235 | 1.039 / 1.037 | 15.64 / 13.65 | 72.75 / 47.39 | **1.025 / 1.004** |

Random placement would put about 0.247 of co-routed pairs on the same rank. At these caps step time is set mostly by the CPU path at 67 GiB and by per-rank bytes at 76 GiB, so a 0.5% better load balance doesn't show.

## 4. Build manifests ([`manifests/`](manifests/), checksums in `SHA256SUMS.json`)

Each layer entry has:
- `up_bits[256]` and `down_bits[256]`
- `gpu_pair_menu` (at most 3 pairs)
- for 4x96 GiB EP4+CPU only, `rank[256]` and `cpu_67/68/72/76[256]` (1 = CPU)

Non-routed tensors are fixed:
- **6-bit EXL3:** attention wqkv/wo (64 layers), the layer-0 dense FFN, the shared experts (63 layers) and `output.weight`. That is 20.80 B parameters, 14.53 GiB.
- **Unquantized:** `tok_embeddings` F32 (8.00 GiB), router `gate_kernel` BF16 (0.25 GiB), expert-output scales F32 (0.49 GiB), and router bias and norms (0.01 GiB).

Routed metadata uses the 80 KiB-per-expert planning convention behind every GPU cap (1.23 GiB). Nominal bpw uses HawkBearPig v2's basis: all attention, dense, shared, routed and output matrices. [`manifest_verification.json`](manifest_verification.json) re-derives sizes, nesting, per-rank caps and pair menus from each manifest alone; all pass.

| Manifest | Routed GiB (routed bpw) | Model total GiB | Nominal bpw | Routed MiB/token | Work fit / dev | Tool fit / dev |
|---|---:|---:|---:|---:|---:|---:|
| `pandora_residence_3pair_67_to_76` (agentic guard, fresh EP4 map) | 381.74 (3.030) | 406.26 | 3.086 | — | 1.025 / 1.004 | 0.929 / 0.989 |
| `pure_vram_3pair_290_sm` | 365.375 (2.900) | 389.89 | 2.958 | 12,316 | 1.000 / 1.052 | 0.998 / 1.034 |
| `pure_vram_3pair_290_sm_agentic_guard` | 365.375 (2.900) | 389.89 | 2.958 | 12,316 | 1.052 / 1.005 | 0.964 / 1.016 |
| `pure_vram_3pair_308_sm` | 378.35 (3.003) | 402.86 | 3.059 | 12,410 | 0.946 / 0.981 | 0.957 / 0.977 |
| `pure_vram_3pair_308_sm_agentic_guard` | 379.43 (3.011) | 403.94 | 3.068 | 12,408 | 1.007 / 0.922 | 0.913 / 0.943 |

**4x96 GiB EP4+CPU per cap** (routed GiB on the fullest rank / host routed GiB, mirrored on both sockets):

| Cap | Fullest rank | Host, mirrored |
|---:|---:|---:|
| 67 | 66.99 | 230.1 |
| 68 | 68.00 | 222.0 |
| 72 | 72.00 | 190.1 |
| 76 | 75.99 | 158.1 |

**Pure-VRAM manifests.** The plain names carry the broad-mix schedules reviewed earlier. The `_agentic_guard` files are for agentic-coding deployments. The "3.08" class is speed-matched to v2 and uses 378–379 GiB of the 385 available. Its nominal 3.06–3.07 bpw is below v2's 3.116 because the head is 6-bit, not BF16. Rank placement for all-GPU builds depends on the deployment and is not included.

## Limits

- **Proxy indices.** The error indices are the residence-DP proxy, not teacher KL. Dev is not independent for the guard (both agentic) or for the 510 measured experts.
- **Flip model assumptions.**
  - Independent Gaussian score noise, with σ interpolated between 19 measured layers.
  - All native-3.25 router noise is attributed to routed experts. That gives an upper bound on how much a schedule changes it.
  - Margins below BF16 resolution put a floor of about 1.6% under the predicted mismatch in L1–3; deltas cancel it.
- **Modeled latency.** Latency is still the `residence_sim` model with width-invariant AVX-512 decode. Rank effects under ±1% are below its precision.
- **Planning metadata.** The 80 KiB per expert is a planning figure. HawkBearPig v2's layer-1 size in its quantization report suggests about 50 KiB, so the per-rank caps are slightly conservative.

## Reproduce

```powershell
.\venvs\ergo-route\Scripts\python.exe tools\claude_production_prep.py all
```

`all` runs the stages router, guard, vram, elastic, audit, manifests and verify. The router stage takes about 1 min, each elastic variant about 5 min, and the rest seconds. The manifest choices are flags: `--pandora guard|base`, `--pandora-rank repartitioned_reoptimized|cap160_rank`, `--vram base|guard`.
