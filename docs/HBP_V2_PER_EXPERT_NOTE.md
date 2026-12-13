# Note: HawkBearPig Ergo-EXL3-3.08bpw-v2 and its per-expert widths

13 December 2026 · Read of the public release, no local build

Source: https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2 at `4e6532c0`. The small files used below are copied in `runs/hbp-v2-ref/`. None of the 437 GB of weights were downloaded.

## Short answer

The widths are calibrated per expert, but **only upward**, on top of a fixed per-layer base.

1. **Per-layer base (static in this release).** Every layer starts at the published 3.08 pack's (up, down) widths: `tools_recipeA3.json`, "pack A3". That base already varies with depth. It came from HBP's earlier offline survey, a greedy fit of each layer's error-vs-width curve with MXFP4 as the reference (`research_plan_model.py`, `research_recipe_a.py`).
   - Layers 1–8, 13 and 14: up 2 / down 3
   - Most of layers 9–63: 3/3
   - 3/4 at layers 19, 22, 23, 31, 34 and 37; 4/3 at layer 57
   - 4/4 at layers 35, 36, 38 and 40
   - Attention and shared experts: 6-bit in layers 0–6, 5-bit after
2. **Per-expert promotions (calibrated).** 237 up and 275 down projections get +1 bit: 512 matrices, 370 distinct experts, 45 layers. At 4 MiB each that is +2 GiB, or +0.46% file size. Nothing is lowered. The final width histogram over 32,256 routed matrices is 2: 2,558, 3: 25,348, 4: 4,350.
   - Authoritative widths: `config.json` → `quantization_config.widths.expert_up/expert_down[layer][expert]`.
   - Upgraded experts: `quantization_report.json` → `layers[i].widened`.

## How the promotions were picked

The card says "measured sensitivity across all 16,128 routed experts". The script that picked the final 512 is **not** in the repo. The closest published code is `allocate()` in `tools_ergoq_a.py`, the driver of the halted half-bit "pack A":

- **Score:** each expert's gate-weighted routed output power on the calibration rows, `P_e = Σ_tokens (w_gate · ‖rmsnorm(relu²(x·U)·D)·scale‖)²`, times the layer's measured relative-error curve at each width. This is output-energy weighted, not routing-count weighted.
- **Objective:** minimise `Σ_e P_e·(err_up[k_up] + err_dn[k_dn])` under a memory budget (mean bits per layer) and a read budget. Bits weighted by routing frequency can exceed the uniform width by `read_allowance` (5% in pack A).
- **Search:** a price found by bisection, then the leftover slack spent greedily by gain per bit.
- **Calibration:** layer by layer on the deployed (quantized) stream, LDLQ with the exllamav3 mul1 codebook. Routed fits take the gate weights, output norm and channel sensitivity into account, and down fits absorb part of the up error. Data: 1,440 × 2,048 + 360 × 8,192 tokens (5.9M positions). Half of the 8K windows are NVIDIA agentic/tool examples.
- **Extra up-proj scaling:** in `up_sens_layers` = [1–8, 13, 14] (the 2-bit up layers), up_proj output scales use output-side neuron sensitivity.

## What the release itself shows (`runs/hbp-v2-ref/widened_vs_routing.py`)

- **By depth:** layers 1–10 got no promotions. 8–15: 5, 16–23: 34, 24–31: 121, 32–39: 130, 40–47: 114, 48–55: 51, 56–63: 57. The 4/4 layers can't be promoted because 4 bits is the grid top.
- **Against routing frequency:** promoted experts sit at a median 90th routing-count percentile within their layer. 71% are in the top quartile and 10% in the bottom half. So the pick is mostly hot experts, but not a frequency cutoff: the median falls to about the 61st–67th percentile in layers 56, 57 and 62. That fits a power × error-curve score.

Reported results against the original 3.08 pack: mean KL to BF16 is −18.4% on the 154-row historical set, −23.1% on the 825-row set and −30.2% on the 88-session 8K holdout. All are teacher-forced; no task or generation scores.

## Relevance to our work

- **It backs the swap direction in `ERGO_290_DECISION.md`.** HBP v2 is the "promote hot" half of our demote-cold/promote-hot trade, done up-only at +0.46% size. Their matrix-bit cost (4 MiB) matches ours.
- **A ranking signal to compare.** Our 2.90 ranking uses normalised squared gate shares × HBP depth weight. HBP scores gate-weighted *output* power × the layer error curve, which also counts how large an expert's output is. `route_pass.py` already rebuilds every expert per chunk, so recording `P_e` per expert per domain there would cost almost nothing. Worth testing against the 38 dev sessions as a second ranking.
- **Their promotions show where the 3.08 base is short of bits:** layers 20–47, mostly down_proj in 16–31 and up_proj in 32–47. That is a prior for where our 4/4 or 3/4 promotions should go. They found nothing worth promoting in layers 1–10.
- **Runtime.** v2 needs per-expert widths from 2 to 4 bits in one layer (two widths per layer in practice, sometimes split between up and down). That matches the K≤4 per-bucket Kuiper extension and the "native-hot, K4 GPU" schedule, not the K≤3 prototype. Its layout (`ergoq-2`) also stores an exact BF16 head (4.0 GiB expanded, against about 1.5 GiB at 6 bits) and an FP32 embedding. Standard Transformers loaders can't read it; use `tools/v2/load_v2.py`.
- **Base mismatch.** v2 is 3.08 plus promotions. We use 3.25 widths plus a tail. Their per-expert width lists don't transfer directly, but the promoted expert IDs (`widened`) are a cheap cross-check against our hot list.

## Caveats

- The final selection code is inferred, not published. `allocate()` is the pack A predecessor (half-bit grid). The release uses whole bits 2–4.
- All their fidelity numbers are next-token KL on their own text, with no work-domain rows (Ghidra, HDL, embedded). Nothing here was re-measured locally.
