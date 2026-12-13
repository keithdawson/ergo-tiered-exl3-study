# Ergo overnight results · 13 December 2026

**Decision:** Keep the native 2/3 pair as a serious early-layer candidate. Test a small number of 4/4 CPU exceptions alongside the K≤3 GPU path, and keep a K≤4 GPU option for comparison. The evidence does not yet select a whole-model bitrate.

![Local errors and simulated CPU stalls](../charts/ergo-pilot.png)

## What actually ran

All 192 sampled BF16 experts (16 at each of 12 layers) completed. The source payload was 25.78 GB. Each expert was measured on fixed, unperturbed HBP-prefix activations with BF16 local weights as reference. The fit capture contains 371,889 tokens disjoint by source group from the 38 development sessions (136,446 tokens). The 877,611-token evaluation set stayed sealed. See [protocol](ERGO_290_DECISION.md). This is a stratified pilot, not a population estimate.

### At five total bits per pair, where should the extra bit go?

The pair is written (up, down). The comparison uses the same packed bytes in both arms. Count the experts with lower squared output error after expert normalization and weighting each occurrence by gate².

| Sampled layers | Prefer 2/3 | Prefer 3/2 | Prefer 2/3 on tool spans |
|---|---:|---:|---:|
| 1, 3, 4, 5, 7 | 80/80 | 0/80 | 80/80 |
| 16, 19 | 30/32 | 2/32 | 30/32 |
| 35, 39, 40, 60, 63 | 24/80 | 56/80 | 25/80 |

The up/down preference reverses with depth in this sample. A simple kernel prototype should support both orientations. There is no evidence here for a single sharp transition layer.

### What happens when we remove a bit?

Each cell is the square root of summed gate²-weighted squared expert error divided by summed gate²-weighted BF16 output energy over sampled assignments. Each layer aggregates 16 experts. These are local errors, not model KL. The fresh control keeps the shipped up projection and re-encodes down at its original width. Down-2 changes only that width, with identical calibration data. The last column re-encodes both matrices.

| Layer | Native | Shipped | Fresh control | Down-2 | Both 2-bit |
|---|---|---:|---:|---:|---:|
| 1 | 2/3 | 1.50% | 1.45% | 2.71% | 2.70% |
| 3 | 2/3 | 3.82% | 3.80% | 7.11% | 7.07% |
| 4 | 2/3 | 3.71% | 2.89% | 5.25% | 5.22% |
| 5 | 2/3 | 3.24% | 3.07% | 4.80% | 4.70% |
| 7 | 2/4 | 4.32% | 4.15% | 8.50% | 8.31% |
| 16 | 3/3 | 6.26% | 5.66% | 10.32% | 11.37% |
| 19 | 3/4 | 3.23% | 3.06% | 7.19% | 8.15% |
| 35 | 4/4 | 5.08% | 4.72% | 12.38% | 17.04% |
| 39 | 4/3 | 7.06% | 6.38% | 11.50% | 15.91% |
| 40 | 4/4 | 4.61% | 4.35% | 11.21% | 16.26% |
| 60 | 4/4 | 5.97% | 4.70% | 11.76% | 17.06% |
| 63 | 3/3 | 7.64% | 7.22% | 10.13% | 12.73% |

Six experts exceeded twice the shipped gated error power even in the fresh down-only control. Those were L1/E96, L1/E97, L3/E99, L3/E174, L4/E157 and L39/E209. These are candidates for retaining shipped weights and for a larger calibration comparison. The spike cannot be attributed entirely to bitrate. The pilot checked 106 encoded matrices against the native decoder, with identical inner trellises. Effective matrices can differ slightly due to transform precision.

### Why the depth probe cannot set tool-specific layer weights

The twelve-profile synthetic experiment completed all 64 layers. I repaired a singleton-axis indexing error in the bootstrap report, then verified all 108 aggregate KL, NLL and accuracy entries against the original scorer. The no-noise repeat differed from baseline. The initial layout let otherwise equivalent streams land in different compute batches. This makes it hard to identify small perturbation effects.

| Measure | No-noise repeat | Uniform 4% routed noise | Uniform 2% routed noise |
|---|---:|---:|---:|
| Assistant KL | 0.003242 | 0.005742 | 0.004227 |
| Tool-span KL | 0.002069 | 0.002722 | 0.002072 |

KL here is HBP vs the replay, in nats per next-token target. The 95% paired bootstrap intervals for tool-span KL reductions from halving noise in each individual quarter all span zero. The panel has 16,044 tool targets in 22 source groups, including only 184 early targets in four groups through position 512. Treat the probe as inconclusive for depth-specific tool weights.

## Actual early-layer substitution with matched batches

I replayed the 38 development sessions through all 64 layers with four streams. All streams use identical row order, chunk boundaries and shapes. The unchanged repeat matched every stored top-eight expert set across all routed layers and exactly reproduced the baseline metrics. The new test replaces the down projections only for the 16 pilot experts each in L1, L3 and L4. All other weights including L2 stay fixed. The d3 control and d2 candidate were both fitted from BF16 with the shipped up projection on the same calibration tokens.

| Target mask | Targets | Fresh d3 KL | Fresh d2 KL | d2 minus d3, paired 95% interval |
|---|---:|---:|---:|---:|
| All assistant tokens | 48,748 | 0.003582 | 0.003530 | −0.000053 [−0.000498, +0.000362] |
| Tool spans | 16,044 | 0.002581 | 0.002826 | +0.000245 [−0.000462, +0.001373] |
| Tool spans at 4,097–8,192 | 9,057 | 0.000733 | 0.000904 | +0.000171 [−0.000142, +0.000806] |

KL is measured from the shipped pack to each stream in nats per next-token target. The intervals resample source groups 10,000 times. The difference is between two divergences from the same shipped reference. It does not measure KL against BF16, equivalence, generated tool success or the effect of demoting a whole layer. Tool spans through position 512 had just 184 targets in four groups yet accounted for about 49% of d2 tool KL. We need more early calls before trusting that bucket.

At the final layer, expert set overlap with the shipped baseline was 81.14% for fresh d3 and 81.11% for d2. Substitution at unchanged width already changes many late routes. Avoid treating routing churn as a direct measure of output quality. On the 48,748 assistant targets, the d2 stream's teacher-forced next-token accuracy differed from shipped by −0.014 percentage points. For non-tool assistant targets the d2 minus fresh d3 difference was −0.076 percentage points, with an exploratory 95% interval [−0.169, −0.006]. Check this again with independent examples given the number of comparisons.

**Next decision:** Compare a contiguous L1–4 substitution against both an unchanged replay and a same-width re-encode, with all 1,024 down projections. The current test covers 48 of them. Do not extrapolate the result linearly. No full four-layer prefix, additional BF16 shards, or teacher forward were needed for this test.

The [paired report](../data/early-splice/paired.json) comes from `python tools/splice_summary.py`. This follow-up completed at 09:53 Central on 13 December 2026.

## CPU exception experiment

With 76 GiB of routed storage on each EP4 rank, the 2.75 bpw schedules below all use 346.5 GiB of routed trellises. Dispatch is simulated by replaying the dev sessions' original expert IDs. Individual exceptions replace 3/3 with 4/4 and reside only on CPU, at most two per layer. The rest of the schedule is adjusted to keep packed bytes constant. Ordinary cold CPU offload is additional.

| Mode | CPU dispatch | Any CPU visit per token-layer | Predicted noise ratio |
|---|---:|---:|---:|
| GPU K≤3 | 4.263% | 27.14% | 1.4590 |
| 16 limited CPU exceptions | 4.374% | 27.81% | 1.4506 |
| 32 limited CPU exceptions | 4.399% | 27.96% | 1.4474 |
| 64 limited CPU exceptions | 4.363% | 27.79% | 1.4468 |
| GPU K≤4 | 4.718% | 29.54% | 1.2783 |

The proxy uses interpolated errors and a depth prior. It is not measured model quality. The low-cost exception path has modest predicted benefit. It does not close the gap to the K≤4 model. At 2.50 bpw, by contrast, K≤3 and K≤4 were much closer (1.8502 vs 1.8469). Benchmark the simple path at that size first. No hardware latency or GPU speedup claim follows from the dispatch simulation.

## Per-layer placement replay after Neon's update

I tested the idea of spreading experts that fire together across the four GPUs. The comparison uses a guarded native-hot schedule with 2/2 cold experts. This is a separate experiment from the limited 4-bit exceptions above. For each layer the optimizer used training routes with a 70/30 work/tool sampling mix. It swapped experts of the same tier, kept exactly 64 per GPU with identical hot/cold counts, and constrained changes to the popularity balance. I checked those invariants and capacity separately for every rank. No model parameters were permuted.

On the 2.75 schedule in the 38 held-out development sessions, same-rank pairs fell from 24.46% to 22.50%. Before offload the busiest rank averaged 3.49 versus 3.30 distinct active experts at one token. The advantage narrowed to 46.08 versus 45.88 at eight sessions with nine consecutive positions each. This suggests prioritizing placement for daily small batches and balancing CPU reads across layers for large verification batches.

For the table below, both strategies use the new rank assignment. One fills each GPU by dispatches per byte. The other evicts the least popular experts within layers, prioritizing the layer with the smallest next cumulative expected offloaded bytes on that rank. The latter is a greedy approximation to minimizing the maximum expected CPU read burden and is not an exact minimax solution.

| Routed bpw | GPU budget | Mean excess CPU time by dispatch density | Layer-balanced mean | Layer-balanced p95 |
|---|---:|---:|---:|---:|
| 2.75 | 72 GiB | 58.2 µs | 5.4 µs | 44.4 µs |
| 2.82 | 72 GiB | 116.4 µs | 21.9 µs | 134.2 µs |
| 2.90 | 72 GiB | 174.7 µs | 60.4 µs | 243.8 µs |
| 2.75 | 76 GiB | 5.1 µs | <0.1 µs | 0.0 µs |
| 2.82 | 76 GiB | 24.6 µs | 0.3 µs | 0.0 µs |
| 2.90 | 76 GiB | 64.6 µs | 4.8 µs | 37.7 µs |

These are simulated excess times per token-batch and layer under eight sessions, nine consecutive positions each, across 1,024 sampled batches and all 63 routed layers. They compare unique expert bytes at 900 GB/s aggregate on CPU and 1,500 GB/s per GPU. They exclude communication, compute, real speculative acceptance and runtime overflow. The nine positions are observed consecutive tokens rather than actual speculative branches. The result supports testing both 2.75 and 2.82, with the choice depending on actual available routed memory and quality. It does not establish zero stalls or a throughput gain on the server.

## Reproduction and boundaries

- `python tools/overnight_review.py` checks all 192 result records and writes [the per-layer CSV](../data/pilot-192/layers.csv).
- `python tools/depth_summary.py` regenerates [the synthetic depth report](../data/depth-a/bands.json).
- [EP4 capacity and co-activation replay](../data/ep4-replay/replay.json) is generated by `tools/ep4_replay.py`.
- [Matched CPU replay](../data/check-290/schedules.json) records individual exception choices.
- The original checkpoint was not overwritten. This study does not measure a complete mixed pack, BF16 teacher KL, or target hardware latency.

