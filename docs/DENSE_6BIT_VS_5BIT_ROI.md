# 6-bit vs 5-bit vs BF16 Dense Layers (Attention, Shared Experts & Head)

This note documents why our 4x96 GiB EP4+CPU build keeps attention, shared experts, and the output head at **6-bit EXL3** rather than dropping dense layers to 5-bit or keeping them in BF16.

## Measured KL-per-GiB Economics

Using HawkBearPig's published Ergo EXL3 measurements (`3.25bpw` @ `7bdc9cac`, `3.23bpw` with 6-bit dense, `3.08bpw` with 5-bit dense, and `3.08bpw-v2` @ `4e6532c0`):

| Change | Size Saved (Total / per GPU) | Approx. ΔKL (nats) | KL Cost per GiB Saved | Runtime / Kernel Impact |
|---|---:|---:|---:|---|
| **Dense + head: BF16 -> 6-bit** | **24.22 GiB** (`6.06 GiB/GPU`) | ~0.0021 | **0.000087 nats/GiB** | ~2.6× faster dense reads at C=1; big VRAM win |
| **Routed experts: 3.23 -> 3.08 bpw** | ~18.9 GiB (`4.7 GiB/GPU`) | ~0.0023 | **0.000120 nats/GiB** | Mixed-width routed trellises |
| **Dense + head: 6-bit -> 5-bit** | **2.17 GiB** (`0.54 GiB/GPU`) | ~0.0005 | **0.000230 nats/GiB** | Touches 100% of tokens/tool calls + requires `K=5` dense kernel |

## Why 6-bit Dense Wins for 4x96 GiB EP4+CPU

1. **Best KL-per-GiB of the entire model is `BF16 -> 6-bit`:** Quantizing dense layers + shared experts + output head from BF16 (`38.75 GiB`) to 6-bit (`14.53 GiB`) recovers `24.22 GiB` (`6.06 GiB/GPU`) at the lowest KL cost per GiB (`0.000087` nats/GiB) *and* cuts per-token dense memory reads by ~2.6× at low concurrency.
2. **Dropping dense from 6-bit to 5-bit is a bad trade:** It recovers only `2.17 GiB` total (`0.54 GiB/GPU` — about ~30 routed experts/GPU) while paying **~2× worse KL/GiB** (`0.000230` nats/GiB) than trimming routed experts (`0.000120` nats/GiB), and it perturbs **100% of tokens** (attention Q/K/V/O, shared expert, and LM head logits — the exact path tool-call delimiters and schema keys always traverse).
3. **Cleaner kernel surface:** Keeping dense layers at 6-bit avoids maintaining a `K=5` dense EXL3 kernel path while keeping the routed kernel surface to `K in {2, 3, 4}`.
4. **Open question worth verifying on RunPod:** If BF16 teacher KL is measured end-to-end on long tool-call traces, testing **`lm_head` at 6-bit vs 8-bit** (~0.3 GiB delta) is cheap and worth checking separately from attention/shared experts.
