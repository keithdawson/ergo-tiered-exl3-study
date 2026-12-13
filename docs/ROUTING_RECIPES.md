# Reproduction recipes

## 1. Check the published results

Use the CPU instructions in the [README](../README.md). This is the reproducible path for the pilot table. No downloads beyond NumPy are needed. The [methods](ROUTING_METHODS.md) describe the six aggregate arrays and the row split.

## 2. Prepare a new corpus

These optional scripts regenerate a **comparable** corpus. Live API results, source revisions, example selection and availability can change. A small number of locally authored seed rows are omitted. The manifests in results/ are frozen records with hashes, not pointers to hosted text. The raw corpus and checkpoints are intentionally absent. The source providers' terms and attribution requirements apply to any copies you fetch.

Start at the repository root with Python 3.11. Place the pack's tokenizer.json and chat_template.jinja in models/Ergo-EXL3-3.25bpw-HawkBearPig/. Keep just one Ergo directory under models. Check the tokenizer SHA-256 against [the fit manifest](../data/routing/v2/fit.json). The pack has no automatic BOS. Do not use the builder's character estimate for a measured run.

```sh
python -m pip install numpy tokenizers jinja2 pyyaml requests pyarrow
python ergo_calib_corpus/tools/fetch_public.py --cache cache/public
python ergo_calib_corpus/tools/field_data.py
python ergo_calib_corpus/tools/kicad_fixture.py
python ergo_calib_corpus/tools/bench_sessions.py
python ergo_calib_corpus/tools/board_sessions.py
python ergo_calib_corpus/tools/build.py
```

The first command after installation reads the [source registry](https://github.com/keithdawson/ergo-calibration/blob/main/ergo_calib_corpus/src/_public_sources.yaml). Check its log for skipped or failed sources. Field and KiCad scripts derive layout measurements and inventories from public engineering fixtures. The bench script executes its own inline Python examples. It does not run downloaded code or commands from conversations. The board session script builds simulated reviews from pinned source files. The final command creates local v1 data, including language exclusions for v2.

**Network and disk costs.** The following refresh can use multiple gigabytes. The English subject collector alone reads 21 Wikimedia parquet shards by default. Run in a fresh checkout or preserve your old generated sources first. The agent staging script checks SHA-256 hashes on four [SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) shards and a 96 MiB range from [Nemotron SFT Agentic v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2). The math and STEM sampler reads [Nemotron Post-Training Dataset v1](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1). These are specific subsets, not a reconstruction of an unspecified 11-domain mix.

```sh
python ergo_calib_corpus/v2/tools/work.py
python ergo_calib_corpus/v2/tools/stage_agentic.py cache/agentic
python ergo_calib_corpus/v2/tools/agentic_build.py cache/agentic
python ergo_calib_corpus/v2/tools/reason.py
python ergo_calib_corpus/v2/tools/languages_build.py
python ergo_calib_corpus/v2/tools/subjects_build.py --cache cache/subjects
python ergo_calib_corpus/v2/tools/assemble.py --preview
python ergo_calib_corpus/v2/tools/assemble.py
```

Review domain coverage before assembly. Rate limits can require retries. The selector deduplicates normalized text, reserves groups for evaluation, balances domains and solves each bucket's remaining token budget with whole rows. It cannot fill a bucket if its source pool is too small. Groups are repositories for coding trajectories, task IDs for tool sessions, question hashes for reasoning, and documents or example IDs for other sources. The independent evaluation set can still contain similar templates.

| Bucket | Routing | Separate evaluation |
|---|---:|---:|
| Technical work | 2,000,000 | 242,589 |
| Agentic and protected formats | 1,000,000 | 130,826 |
| Math and STEM | 500,000 | 63,570 |
| Protected languages | 500,000 | 82,171 |
| Contrast subjects | 1,000,000 | 288,494 |
| Contrast languages | 500,000 | 69,961 |

The frozen fit set includes 208 rows of at least 6,000 tokens. Of 65 SWE-smith rows, 63 are chronological prefixes ending at tool boundaries. All 81 selected Nemotron tool sessions are complete. Never treat an excerpt as proof of task completion. The technical and general language subsets differ in subject matter, which confounds language comparisons.

## 3. Collect routes on your own machine

The runner targets the [HawkBearPig 3.25 EXL3 mul1 layout](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.25bpw). Install a compatible CUDA PyTorch build, safetensors and Transformers with native Ergo support. The original environment used Python 3.11, torch 2.14.1+cu130 and transformers 5.27.1. Supply the full pack including SHA256SUMS and verify its files before beginning. The exported runner uses the long-run forward implementation. The pilot predates its two-file checkpoint change.

For 5.5M tokens, allow for roughly 459 GB of weights, 360.45 GB of alternating FP32 state, 8.32 GB of route arrays, and additional working space. Each full pass writes about 11.5 TB of layer outputs. Use fast scratch storage. The examples below are single-line commands. Replace the paths if necessary.

```sh
python tools/ergo_stream/route_long.py --pack models/Ergo-EXL3-3.25bpw-HawkBearPig --corpus ergo_calib_corpus/v2/fit/data --out runs/fit --state scratch/fit
python tools/audit_ergo_routes.py runs/fit --manifest ergo_calib_corpus/v2/fit/manifest.json
python tools/aggregate.py runs/fit ergo_calib_corpus/v2/fit models/Ergo-EXL3-3.25bpw-HawkBearPig/tokenizer.json scratch/fit.npz
python analyze.py --input scratch/fit.npz --csv scratch/comparison
```

For a small test, copy a handful of whole rows to a separate directory and run only the first command using that directory and new output and state paths with --stop-after-layer 3. A full run resumes with the same command and unchanged inputs. Keep the two state files as a pair. Never run two writers on the same state.

The runner's eval.json scores its **input** corpus. The aggregate script does a retrospective row split on that corpus and requires at least two rows per domain. It does not consume the separate evaluation set. Keep the latter untouched until you freeze model variants and evaluation criteria. For a final evaluation, fix expert choices using fit data only and score both models on identical held-out rows. Do not rerank using evaluation routes.

### Overlap CPU state I/O

The long runner now prefetches the next chunk and persists the previous one while the GPU computes the current chunk. Layer loading and expert reconstruction are unchanged. The two state files have independent pinned buffers, about 2 GiB each at the default chunk size. Blocking GPU transfers on the main thread protect buffer ownership. The writer flushes route arrays and syncs the destination state before updating progress. The final write drains before swapping layer roles.

For a serial comparison add `--sync-io` and use fresh output and state paths. Test several chunks on identical data and compare arrays, throughput and exposed wait times. The wait counters include startup and drain. They exclude host/device copies. The published pilot predates this optimization. Checkpoints fingerprint the runner code, so resume earlier runs with their original scripts.

## 4. Publish a comparison

Report the commit, weight revision, domain and length mix, token masks, split unit and byte budget. For an actual quant, include teacher KL, tool validity and speed at fixed context and concurrency. Include sample counts and report the worst domain. Share a small aggregate table first and link the command and the failure cases. The [experiment form](https://github.com/keithdawson/ergo-calibration/issues/new?template=experiment.md) has a starting template.
