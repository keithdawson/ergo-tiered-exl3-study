# Research, Quantization & Placement Tools (`tools/`)

This directory contains the actual Python scripts used to fetch selective BF16 experts, encode EXL3 trellises, run full-model splice & cross-layer A/B probes, plan tiered bit allocations, simulate EP4/CPU placement, and generate the charts in `../charts/`.

> **Standalone CPU verification scripts** (pre-wired to `../data/` with zero extra setup) live in [`../scripts/`](../scripts/): `analyze_routes.py`, `kl_budget_check.py`, and `inspect_study.py`.
>
> **Layer-streaming routing & corpus pipeline** lives in the companion repo: **[`keithdawson/ergo-calibration`](https://github.com/keithdawson/ergo-calibration)** (`tools/`, `ergo_calib_corpus/`, `analyze.py`, `RECIPES.md`, and unit tests).

---

## 1. Selective BF16 Fetching & EXL3 Pilot Quantization

| Script | Purpose |
|---|---|
| `fetch_ergo_bf16_experts.py` | **HTTP range-request fetcher** that downloads *individual* BF16 expert tensors from `TheDrummer/Ergo-397B-A17B-v1` on HuggingFace (or a tier list) without pulling the full 794 GB model. Great for fast targeted RunPod experiments. |
| `pilot_codec.py` | `exllamav3` (`mul1` trellis) per-matrix EXL3 encoder + Hessian quantization wrapper. |
| `pilot_measure.py` | Evaluates encoded `(up_bits, down_bits)` variants against real BF16 expert outputs on `fit`/`dev` hidden states (gated RMS, tool SSE). Respects `ERGO_PILOT_CAPTURE` and `ERGO_PILOT_STORE` env vars. |
| `pilot_summary.py` | Aggregates the 192 per-expert JSON records (`data/pilot-192/experts/`) into `layers.csv` and `summary.json`. |
| `pilot_placement.py` | Evaluates placement and layer-level error tradeoffs from the pilot measurements. |
| `pilot_rare.py` | Inspects rare/long-tail expert sensitivity in the pilot sample. |

## 2. Full-Model Splice KL & Cross-Layer A/B Probes

| Script | Purpose |
|---|---|
| `splice_probe.py` / `splice_summary.py` | Splices real re-encoded BF16 matrices into the 64-layer forward pass (`early-splice` L1/L3/L4 `down-2` test) and computes cluster-bootstrapped paired KL / tool-call accuracy. Respects `ERGO_STATE_DIR`. |
| `cross_plan.py` / `cross_encode.py` / `cross_forward.py` / `cross_summary.py` | Equal-byte cross-layer A/B suite (`1,472 MiB` saved across L1 vs L40: `less_early`, `middle`, `more_early`). Respects `ERGO_PILOT_STORE`, `ERGO_CROSS_TMP`, `ERGO_STATE_DIR`. |
| `gemini_l10_v2_fetch_stage.py` / `gemini_l10_v2_encode.py` / `gemini_l10_v2_forward.py` | Pristine-Hessian `v2` L10 + L40 224-expert same-width union runner (`H.clone()` verified width-order invariant) producing `data/l10-l40-union/`. |
| `gemini_test2_cpu.py` | Dual-socket NUMA mirrored vs sharded true 63-layer step p95 simulator + 30% tool-weighted `P_e` vs `gate²` check (`data/placement-v2/`). |
| `gemini_energy_ranking.py` | Zero-leak fit-only `P_e = Σ g² · mean(y_shipped²)` vs `gate²` ranking check on the 192-expert pilot (`data/energy-ranking/`). |
| `kl_depth_probe.py` / `depth_summary.py` | Controlled synthetic depth-band perturbation probe across all 63 layers (`data/depth-a/`). Respects `ERGO_STATE_DIR`. |

## 3. Tier Planning, Bit-Swap Optimization & EP4/CPU Simulation

| Script | Purpose |
|---|---|
| **`allocate_ergo.py` ★** | **Standalone, RunPod-ready CLI allocator (NumPy-only, zero private paths).** Runs directly on `../data/`, takes any `--target-gib` / `--target-bpw` in `--mode pure-vram` or `--mode hybrid-ep4 --gpu-cap-gib <GiB>`, enforces `--max-pairs 2|3`, multi-tier domain shedding (`--tier-preset tiered-work|agentic-heavy|keep-raw` + `--domain-weights`), and empirical sell envelopes, and accepts drop-in RunPod overrides (`--layer-weights`, `--move-prices`, `--extra-traffic`, `--down-proxy`, `--envelope`; `--dump-templates` writes example schemas). Emits exact `(63, 256)` JSON + NPZ build manifests. |
| `claude_residence_dp.py` | Full residence-aware unified `(u, d, residence)` Lagrangian DP & pure-VRAM optimizer from the lab study (expects original local route/session caches). |
| `claude_production_prep.py` | Production manifest builder & SHA256 verifier (router-margin audit, nested elastic `67↔76 GiB/GPU` EP4+CPU manifests, pure-VRAM manifests). |
| `plan_tiered_exl3.py` | Earlier KL-weighted dual-bucket EXL3 dynamic-programming tier planner + 4×96 GiB VRAM breakdown + `tiers.json` exporter. |
| `check_290.py` | Runs the 48-expert equal-byte BF16 bit-swap sweep (`data/check-290/pilot.csv`) and the 12,096-row CPU-vs-GPU overlap simulation (`layers.csv`, `summary.csv`). |
| `ep4_replay.py` | Generates candidate `(63, 256)` bit-width schedules (`2.75`, `2.82`, `2.90`), runs co-activation anti-affinity 2-opt EP4 partitioning, and compares density vs layer-balanced minimax CPU eviction (`data/ep4-replay/`). |
| `gemini_placement_bench.py` | 2M-context floor (`62/68/72/76/78 GiB/GPU`) & realistic overhead stress test (width-scaled CPU decode, `0–50 µs` dispatch floors, single- vs split-socket NUMA bandwidth) (`data/placement-2m/`). |
| `limited_cpu.py` | Selects dispatch-limited 4-bit CPU exception candidates. |
| `night_fit.py` | Fits empirical per-layer error models from the 192-expert BF16 pilot. |
| `check_neon_assumptions.py` | Independent verification of routing overlap, KL-per-byte weighting, and VRAM/CPU bandwidth assumptions. |

## 4. Chart Generation

| Script | Output Chart |
|---|---|
| `plot_exposure.py` | `charts/v1-exposure.png`, `charts/v2-exposure.png` |
| `plot_pilot.py` | `charts/ergo-pilot.png` |
| `plot_290.py` | `charts/check-290-trade.png` |
| `plot_discord_cards.py` | `charts/discord-domain-routing.png`, `charts/discord-quant-physics.png` |
| `plot_exp3.py` | `charts/exp3-l10-l40-union.png` |

---

## Portability Note for RunPod / Linux

Local Windows scratch paths have been parameterized with environment variables (`ERGO_PILOT_CAPTURE`, `ERGO_PILOT_STORE`, `ERGO_CROSS_TMP`, `ERGO_STATE_DIR`). Several lab scripts (`pilot_measure.py`, `splice_probe.py`, `cross_forward.py`, `check_290.py`) expect the original lab directory layout (`runs/...`, `ergo-calibration/...`) if invoked directly — inspect the top ~20 lines of each script before running on RunPod, or use the pre-wired scripts in `../scripts/` for immediate CPU reproduction.
