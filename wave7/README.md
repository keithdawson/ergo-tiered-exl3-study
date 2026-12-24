# Wave 7 Encoder, Verifier, and CPTC Viterbi Kernels

This directory contains the offline quantization, verification, evaluation, and fused LUT Viterbi CUDA encoder code used to produce all three full 64-layer Ergo Wave 7 checkpoints:

- **Arm A (`Ergo-EXL3-3.08bpw-Agentic`):** standard EXL3 `mul1` codebook, targeted 90-domain allocation, 6-bit dense/attn/shared L0–63, exact `BF16` `lm_head`, `F32` embeddings (`383.1 GiB` routed / `409.7 GiB` total).
- **Arm B (`Ergo-EXL3-CPTC-E2M5-3.08bpw-Agentic`):** `cptc-e2m5-q6-l16` codebook on the exact same Arm A widths (`383.1 GiB` routed / `409.7 GiB` total).
- **Hawk-Match (Arm C):** standard EXL3 `mul1` codebook on `@hawkbearpig`'s `3.08v2` widths (6-bit dense L0–6, 5-bit dense L7–63; `385.0 GiB` routed / `409.7 GiB` total).

See [`../docs/WAVE7_RESULTS.md`](../docs/WAVE7_RESULTS.md) for the full `v3/dev` results and the [live interactive atlas](https://keithdawson.github.io/ergo-tiered-exl3-study/).

## Directory Layout

- `tools/` — Wave 7 quantization, verification, evaluation, and codebook scripts:
  - `ergoq_w7.py` — streaming 2-layer-chunk 64-layer quantizer with memmapped F32 activations and per-layer scale evidence.
  - `codec.py`, `codebooks.py`, `exl3_mul1.py`, `cptc_lib.py` — `mul1` and `cptc-e2m5-q6-l16` codebook definitions, independent pure-Python oracles, and FP32 LUT reconstruction.
  - `scale_policy.py` — scale-vector zeroing and policy helpers.
  - `reader_fwd.py`, `reader_np.py`, `eval_w7.py` — checkpoint readers and BF16-teacher KL/disagreement evaluator.
  - `verify_w7.py`, `orchestrate.py`, `arch.py` — integrity verifier, run orchestration, and Ergo architecture specs.
- `cptc-accel/` — Isolated offline CUDA encoder package (source files and public CPU/GPU qualification logs only; no compiled binaries):
  - `csrc/kernels_exl3_lut.cu` — fused explicit-LUT Viterbi CUDA kernels (generic and optimized paths) plus comparison benchmark kernel.
  - `csrc/kernels_fp32_exact.cu` — exact FP32 reference CUDA kernel.
  - `csrc/cptc_viterbi_host.cpp` — host wrapper and dynamic `nvcuda.dll` CUDA Driver API loader.
  - `build.py`, `cptc_accel.py`, `test_cpu.py`, `qualify_gpu.py` — build and qualification harness.
  - `cpu_tests.json`, `gpu_qualification*.json` — recorded CPU/GPU qualification results.
  - `NOTICE.md` — full MIT and Apache-2.0 third-party license texts.

## Third-Party Attribution & Licenses

- **CPTC paper:** `arXiv:2611.22019`.
- **ModelCloud GPTQModel (Apache License 2.0):**
  - Repository: <https://github.com/ModelCloud/GPTQModel> @ commit `adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4`
  - The `cptc-e2m5-q6-l16` (`L=16`, `Q=6`) trellis coefficients and Gaussian E2M5 tables in `tools/codebooks.py` / `tools/cptc_lib.py` originate from `gptqmodel/quantization/cptc.py` (`SPDX-FileCopyrightText: 2026 ModelCloud.ai`, Apache-2.0).
  - The benchmark comparison kernel `cptc_gptq_cached_impl` in `cptc-accel/csrc/kernels_exl3_lut.cu` is ported from `gptqmodel_ext/cptc/cptc_kernels.cu` at the same commit (Apache-2.0).
  - **Compatibility note:** `cptc-e2m5-q6-l16` is **not** Eidonix `E2M1` and is **not** compatible with stock `mul1` EXL3 kernels.
- **ExLlamaV3 1.6.8 (MIT License):**
  - The fused LUT-based Viterbi CUDA kernels (`quantize_tiles_lut_generic_impl`, `quantize_tiles_lut_optimized_impl`), thread/occupancy helpers, and dynamic `nvcuda.dll` CUDA Driver API loader pattern in `cptc-accel/csrc/` are adapted from ExLlamaV3 1.6.8 (`Copyright (c) 2025 Turboderp`, MIT), modified to accept an explicit caller-supplied 65,536-entry FP16 LUT on every path.
- Full license texts are included in [`cptc-accel/NOTICE.md`](cptc-accel/NOTICE.md).

## Serving Core References (Weights Only)

No pre-built serving cores are shipped with the Wave 7 checkpoints:

- **Arm A (`mul1`):** Standard EXL3 `mul1` framing (`16x16` tensor-core tiles, `int16` trellis) with `BF16` `lm_head` and `F32` embeddings. Reference implementations:
  - `exllamav3` (`b1adc573`)
  - [`hyperflare-inference` (`ergo-tiered-exl3` branch)](https://github.com/keithdawson/hyperflare-inference/tree/ergo-tiered-exl3)
- **Arm B (`cptc-e2m5-q6-l16`):** Preserves the exact EXL3 `16x16` tile layout and Hadamard transform (`W = diag(suh) H128 W~ H128 diag(svh)`), swapping **only** the `state -> value` lookup table per `codec.json` (`s_t = ((s_{t-1} << K) | c_t) & 0xFFFF`, `value = LUT[s]`). Reference implementations:
  - [`ModelCloud/GPTQModel`](https://github.com/ModelCloud/GPTQModel/tree/adc7c6c7379e6b9c39df0ce5ae155df500a4dcd4) (`gptqmodel/quantization/cptc.py`, `gptqmodel_ext/cptc/cptc_kernels.cu`)
  - `tools/codebooks.py` and `cptc-accel/` in this directory.

## Note on Standalone Reproduction

These scripts were copied directly from the single-RTX-4090 Wave 7 build workspace to preserve exact provenance of the published weights and kernels. Running `ergoq_w7.py` end-to-end requires the original local directory layout, compiled `cptc-accel` extension (`python build.py`), calibration activation memmaps, and `Amazon-FMR/Ergo-bf16` weights.
