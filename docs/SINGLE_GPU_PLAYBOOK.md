# Single-GPU / Low-Budget MoE Quantization Playbook

Hard-won practical lessons from running the **Ergo 1.1T Wave 7** study and follow-on **NemoChonk-Nano-95B** ablations on a single **RTX 4090 (24 GiB, Windows WDDM)** — no multi-GPU node or B200 cluster required.

---

## 1. Storage & Streaming Architecture (Keep the GPU Fed)
- **Stream one layer at a time with `safetensors.safe_open`:** Never load a 60–1,000+ GB teacher model into RAM. Read each layer's tensors directly once per layer from your bulk archive drive.
- **Keep heavy scratch memmaps OFF QLC SSDs:** Put read-mostly teacher weights on the large QLC drive (fast sequential reads), and route double-buffered FP32 activation/residual memmaps to a **fast TLC NVMe**. Sustained heavy writes to a QLC drive crash once the SLC cache fills and stall the GPU.
- **Close/GC `np.memmap` before `unlink()` on Windows:** Deleting an open memmap raises `WinError 32`; explicitly `del buf; gc.collect()` before cleaning up scratch files.
- **Never write huge temp buffers into top-level drive-root folders:** Use a dedicated subdirectory inside an existing workspace/scratch folder.

## 2. Single-24 GiB GPU & `exllamav3` Gotchas
- **Expect ~2 GiB WDDM overhead on Windows:** Always run a `L0–L1` pre-flight check to verify peak VRAM and exact decoder parity before committing to a multi-hour or multi-day encode.
- **Always `.clone()` weight tensors before `quantize_exl3()`:** Stock `exllamav3` `regularize()` mutates the passed `weight` tensor **in-place**. Reusing the same tensor across ablations silently corrupts subsequent runs.
- **Windows PowerShell 5.1 CUDA hiding:** Setting `$env:CUDA_VISIBLE_DEVICES = ""` *deletes* the variable and leaves CUDA visible to PyTorch. Use `$env:CUDA_VISIBLE_DEVICES = "-1"` for CPU-only verification.
- **Always keep a separate venv for newer `exllamav3` builds:** Don't mutate a pinned Wave-7 environment (`1.6.8`) when a newer model architecture needs `1.7.5+` (`nemochonk.py`).

## 3. Calibration Data Matters More Than Codebook Tweaks
Our 1:1 Arm C size-matched comparison against HawkBearPig's `3.08bpw-v2` confirmed that **clean, diverse calibration data dominates fancy codebook tweaks** — if your calibration set misses a domain (e.g., tool calls, code, reasoning), the Hessian (`H = X^T X`) treats those directions as null space and dumps rounding error right onto them.

**Verified public community calibration resources (as of Dec 2026):**
- **Brandon Music (`brandonmusic`):**
  - [`DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset`](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset) (`apache-2.0`, 13-gram decontaminated, zero-ShareAlike tokenized `P_CAL`, `P_QAD`, `P_VAL`, and `sealed_eval_v2`)
  - [`DeepSeek-V4.1-Flash-1214-OnPolicy-T1-Rollouts`](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1214-OnPolicy-T1-Rollouts) (`66,925` on-policy `T=1.0` rollouts, 12 domains)
  - Corpus builder code: [`brandonmmusic-max/TrellisMX-v2`](https://github.com/brandonmmusic-max/TrellisMX-v2)
- **HawkBearPig (`HawkBearPig`):**
  - Deterministic rebuild scripts + pinned HF revisions + SHA-256 manifests (`tools/wide_fetch.sh`, `calrows_v3.py`, `widerows.py`, `toolrows.py`, `longrows.py`) inside [`HawkBearPig/Ergo-EXL3-3.08bpw-v2`](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2) and [`HawkBearPig/ergo-exl3`](https://github.com/HawkBearPig/ergo-exl3) (`Apache-2.0`)
- **Other LIL public calibration sets:**
  - [`local-inference-lab/quant-toolkit`](https://github.com/local-inference-lab/quant-toolkit)
  - [`eidonix/eidocal-ptq`](https://huggingface.co/datasets/eidonix/eidocal-ptq)
  - [`azul-labs/ergo-calibration-traces`](https://huggingface.co/datasets/azul-labs/ergo-calibration-traces) (`MIT`)

## 4. Codebook & PTQ Carryover Tricks (Zero Extra Hardware)
From our **Ergo Wave 7** + follow-on **[`nemochonk-nano-exl3-study`](https://github.com/keithdawson/nemochonk-nano-exl3-study)** ([live Expert Atlas](https://keithdawson.github.io/nemochonk-nano-exl3-study/)):

1. **Skip `CPTC (E2M5 Q=6)` at `K=6`:** It beats `mul1` consistently at `K=2..5`, but crashes at `K=6` because `E2M5 Q=6` caps at `127` unique levels vs `mul1`'s `913`. Keep dense/shared/attention layers at `K >= 6` on `mul1`.
2. **Audit for dead neurons before PTQ (mandatory on `ReLU²` / MXFP4-QAT MoEs):** In `NemoChonk-Nano-95B`, `1,272,835` exact `±0.0` dead `w2` columns pair with tiny nonzero `w1` rows (`~1e-6..1e-4` from UE8M0 weight decay). Stock `exllamav3` `regularize()` checks `abs < 1e-30`, amplifying them `~200–4,400×` before `H_128`. Zeroing `w1[dead] = 0` + locking `w1.svh[dead] = 0` & `w2.suh[dead] = 0` gives **exact `0.0` teacher diff**, needs **zero kernel changes**, and recovers **`+3.8 to +5.0 dB` post-refit** on `L03`.
3. **Replace blind ALS `refit_scales` with 1-scalar `β_e` gain folding on `clamped_relu2` MoEs:** Folding closed-form `β_e = <y, ŷ> / ||ŷ||²` into `w2.svh` (zero runtime cost) beat full `suh`/`svh` ALS refit on **`62–69/72`** Nano experts (`+0.12 to +0.43 dB`) because linear `w1` ALS refit degrades nonlinear `relu²` tails on `L20`/`L37`.
4. **Test `w1 > w2` (`0.5`-bit gap) on `ReLU²` MoEs:** Because `clamped_relu2` squares `w1` errors, `(2.0, 1.5)` beat `(1.5, 2.0)` iso-bytes (`70/72`, `+0.62 dB ref / +0.31 dB β_e`). **Avoid `1.0`-bit gaps** (`(2.5, 1.5)` loses `-0.69 dB` to `(2.0, 2.0)`).
5. **Depth-gate `w1 apply_out_scales=False`:** Helped early/sparse `L03` (`+0.36 to +0.56 dB`, `22–24/24`), **lost** on `L20`/`L37` (`-0.04 to -0.16 dB`). Never flip it globally without checking mid/late layers.
6. **Skip naive ridge-LS `H_mid(Â)` `W2` rewriting:** Zero-centered `(H_hat + λI)⁻¹ C_hat W2` lost `-1.95 to -3.69 dB` (`0–4/72`) by shrinking unfired live `W2` rows on sparse experts.

## 5. Fast Validation Workflow Before Full Encodes
Always run a **10–15 minute stratified ablation across 2–3 layers (early / mid / late)** using disjoint `fit`/`val` groups before committing days of GPU time. For KLD-style diagnostics that cut through harmless phrasing synonyms, track **low-entropy forced-token KL**, **role-sliced Top-1 (`tool_call`, `code`, `eos`)**, and **tail blowup rate (`KL > 0.5 nats`)**.
