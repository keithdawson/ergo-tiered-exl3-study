# Ergo at 2.90 routed bits per weight

13 December 2026 · Development analysis

**Recommendation.** Target 2.90 routed bpw first, keep 2.82 as the fallback and measure the available routed-weight budget under actual KV load. Build for 4-bit GPU execution if we want thousands of high-precision experts. A K≤3 GPU prototype can put a few dozen exceptions on CPU if selected with dispatch frequency in mind. These are different quantization schedules.

![Trade study](../charts/check-290-trade.png)

## A measured bit trade

The overnight pilot has fresh 2/2, 3/3 and 4/4 outputs for the same 48 sampled experts across layers 35, 40 and 60. Up and down are both 33,554,432 weights. Each matrix-bit costs 4 MiB. Dropping a 3/3 expert to 2/2 funds a 3/3 to 4/4 promotion exactly. Native 2/3 → 2/2 only frees half that amount.

I ranked these experts using the fit-side 70% domain / 30% tool mixture of normalized squared gate shares times HBP depth weight. I scored the frozen ranking with the 38 dev sessions, using the sum of squared gate-weighted deviations from BF16 expert outputs divided by the corresponding summed BF16 energy, then taking the square root. The table varies swaps after ranking. It reuses actual paired expert scores. The closest uniform-pair target is 2.896 bpw, or 1,112 MiB for this sample. All choices use the same space.

| 2/2 | 3/3 | 4/4 | Overall RMS | Tool RMS |
|---:|---:|---:|---:|---:|
| 5 | 43 | 0 | 8.62% | 8.27% |
| 9 | 35 | 4 | 7.94% | 6.92% |
| 11 | 31 | 6 | 7.86% | 6.32% |
| 13 | 27 | 8 | 7.88% | 6.33% |
| 19 | 15 | 14 | 8.63% | 6.80% |
| 26 | 1 | 21 | 8.62% | 6.95% |

At six swaps, aggregate error power fell by 16.8% overall and 41.5% on tool spans. Removing any one contribution while keeping both assignments fixed leaves a gain. L40 accounts for most of the reduction. L35 got worse. The sweep is exploratory, and the sample deliberately includes outliers and specialists. This is not an end-to-end KL or task score. Three simultaneous widths within a layer may require another bucket or the CPU exception path. Do not extrapolate six out of 48 to 16,128 experts.

## What the CPU actually has to do

The replay uses the recorded top-eight IDs from the development sessions and 1,024 draws per setting, grouped into distinct sessions. For width nine it takes nine consecutive positions per session. These are observed routes rather than speculative branches. EP4 ranks are balanced for counts and co-activation. Placement evicts low-use experts by layer while charging each rank for mandatory CPU exceptions first. Per-expert storage includes a conservative 80 KiB of metadata.

- The **native-hot** schedule retains HBP widths for selected experts and demotes the rest to 2/2. It includes 1,568 4/4 experts across seven layers and another 4,144 experts with one 4-bit matrix. This approach assumes a 4-bit-capable GPU kernel.
- The **limited** schedule reoptimizes with at most 3 bits on GPU and promotes 32 CPU pairs from 3/3 to 4/4 with no more than two per layer. Of those, 31 fall in L32–63. The fit-side incremental dispatch budget is 0.25 percentage points, with a 1% individual dispatch-share constraint on additions. Ordinary cold CPU offload remains. The **impact** schedule drops those frequency limits but keeps the same count cap. Both schedules use 944 2/2, 1,408 2/3, 13,744 3/3 and 32 4/4.
- All these full schedules use 365.375 GiB of routed trellises, approximately 418.14 decimal GB with existing non-routed weights and metadata unchanged. The archive is distinct from the per-rank resident budget.

**Why individual latency differs from layer latency.** One 4/4 expert has 32 MiB of packed weights. At the assumed 900 GB/s CPU and 1,500 GB/s per GPU this requires at least 37.3 versus 22.4 microseconds of reads. A CPU reading one expert can finish before a GPU reading two. The critical path depends on all assignments and how often each expert is reused.

Example from L40, one session, nine positions, 78 GiB/rank. With two limited exceptions (E122 and E203), a CPU 4/4 expert was active in 57.9% of draws. Mean CPU unique weight demand was 49.3 MiB, including ordinary offload, versus 269.3 MiB on the busiest GPU. With native widths and **all** 4/4 experts forced onto CPU in L40, CPU demand was 1,134 MiB versus 16.2 MiB on the busiest GPU. That would put CPU on the critical path in every L40 draw, even at one session.

## Timing assumptions and sensitivity

No matched 4x96 GiB EP4+CPU hardware timing was available. The memory-only model charges each active expert once. A second scenario also charges CPU decode for repeated uses, using the local Zen 5 desktop proxy in the hybrid calculator and the CPU variant benchmark. Assumptions are two sockets, 88 cores each, 3.8 GHz, 4.9 weights/cycle/core and 87% efficiency. Effective decode work for m uses of one expert is 1 for a single use and 0.58m above one. This is an extrapolation, especially for K4. CPU time is the larger of memory and decode time. The GPU estimate only includes weight reads on the busiest rank. CPU excess is the positive part of CPU time minus GPU time in each batch-layer. This excludes compute and dispatch overhead on GPU, NUMA and link costs, runtime overflow and imperfect overlap. Actual throughput needs a server benchmark.

At 78 GiB per rank, modeled mean **late-layer** CPU excess in microseconds for nine positions per session follows.

| Placement | 1 session | 2 sessions | 8 sessions |
|---|---:|---:|---:|
| K≤3 baseline | 0.92 | 0.41 | 0.81 |
| 32 limited exceptions | 0.90 | 0.41 | 0.91 |
| 32 by predicted gain | 1.82 | 1.35 | 13.00 |
| Native-hot, K4 GPU | 1.03 | 0.52 | 2.66 |

For limited exceptions at one session, a 4/4 CPU expert appeared in 15.72% of late-layer visits and the CPU was estimated to finish last in 3.55% of those visits. With single-token decode those figures were 3.84% and 36.75%. A CPU exception can stall an individual token, even at low concurrency.

For **native-hot over all layers**, the modeled cliff depends strongly on free memory and reuse. The following values are mean CPU excess in microseconds per layer, with the repeated-use decode scenario.

| Routed GiB/GPU | C1 × 9 | C2 × 9 | C8 × 9 | C8 × 5 |
|---|---:|---:|---:|---:|
| 72 | 17.8 | 33.7 | 278.6 | 98.5 |
| 76 | 6.8 | 10.3 | 109.2 | 26.2 |
| 78 | 3.8 | 4.6 | 50.0 | 8.4 |
| 80 | 2.0 | 1.8 | 15.3 | 1.7 |

At C8 × 9 and 78 GiB, the memory-only estimate is 0.34 µs versus 50.0 µs with CPU decode cost. The large gap is the reason to measure repeated-expert service time on the target. With CPU decode charged, the early layers averaged 98.8 µs versus 2.66 µs in late layers. Narrowing draft width also changes token acceptance and number of steps. Lower stall alone does not guarantee higher tokens per second.

[Measured swaps](../data/check-290/pilot.csv) · [Scenario table](../data/check-290/summary.csv) · [Layer details](../data/check-290/layers.csv) · [Schedule counts](../data/check-290/schedules.json) · [Replay code](https://github.com/keithdawson/ergo-calibration)

Reproduce locally with Python 3.11 and NumPy using `python tools/check_290.py` and, with Matplotlib, `python tools/plot_290.py`. The scripts read the saved pilot and routing traces only. No final pack or production placement was changed.

