# Bounded 32K Ring Buffer for Ergo `dspark` Draft KV (+8.29 GiB/GPU at 2M Context)

> **Summary:** In the current Hyperflare Ergo recipe (`hyperflare_recipes/recipes/ergo/pool.py` + `dspark.py`), `Ergo-dspark` stores its 5 BF16 draft KV layers inside the global paged `kv_packed` pool — consuming **`5.00 KiB/token/GPU`** across every cached token (`9.54 GiB/GPU` at 2,000,000 aggregate tokens) — even though `dspark.py` explicitly attends only to a **causal `32,767`-token left sliding window**!
>
> Moving DSpark's KV out of the global page pool into a **bounded 32,768-token circular ring buffer** per active sequence (just like Ergo's 48 sliding-window target layers already use) frees **`8.29 GiB/GPU` (`33.15 GiB` across 4 GPUs)** on 8 live sequences at 2M aggregate context — with **zero change to DSpark's attention math**!

---

## 1. Where the Wasted VRAM Comes From (TP4 Exact Math)

Under TP4 (`num_key_value_heads = 8` → `2` local KV heads per GPU, `head_dim = 128`, `128` tokens per KV page):

| Component | Layers | Dtype | Bytes / token / GPU | Bytes / 128-tok page | At 1M tokens | At 2M tokens |
|---|---:|---|---:|---:|---:|---:|
| **Ergo target global attention** (`every 4th layer`) | 16 | FP8 E4M3 | `8.00 KiB` | `1,048,576 B` (`1.00 MiB`) | `7.63 GiB` | `15.26 GiB` |
| **Ergo `dspark` draft model** *(currently in global pages!)* | 5 | BF16 | `5.00 KiB` | `655,360 B` (`0.625 MiB`) | `4.77 GiB` | `9.54 GiB` |
| **Current combined `kv_packed` stride** | **21** | **Mixed** | **`13.00 KiB`** | **`1,703,936 B`** | **`12.40 GiB`** | **`24.80 GiB`** |

*Note on context limits:* Both `Amazon-FMR/Ergo-bf16` and `Amazon-FMR/Ergo-dspark` declare **`max_position_embeddings = 1,048,576`** (1M max per single request). Throughout this note, **2M tokens** refers to **2,000,000 aggregate cached positions** across concurrent requests and prefix cache (e.g., 2×1M, 8×250K, or warm multi-session prefix caching).

Even when a sequence reaches 250K–1M tokens, `dspark.py` requests a **32,767-token causal left window** — meaning **97% of the draft KV stored in `kv_packed` for a 1M-token sequence is never read again!**

- **Cost of 1 bounded 32,768-token BF16 draft ring (TP4):**
  `32,768 tokens × 5.00 KiB/token/GPU = 160.00 MiB/rank` (`1.25 GiB/rank` for **8 live concurrent sessions**!).
- **Net page payload saved at 2M aggregate tokens (8 live rings):**
  `9.537 GiB − 1.250 GiB` = **`+8.287 GiB/GPU` (`+33.15 GiB` across 4×96 GiB GPUs)** — enough VRAM to keep **~1,400+ additional routed experts** on GPU!

---

## 2. Exact Verified VRAM Budget Table (TP4, 96 GiB GPUs)

Computed directly using the Hyperflare Ergo recipe's real Python page-packing and state-layout helpers (`data/placement-v2/dspark_ring_kv.csv`), assuming `95.5 GiB` usable VRAM per 96 GiB GPU and `9.0 GiB` fixed non-KV overhead (6-bit dense/shared/head, DSpark weights, scales, CUDA/NCCL workspaces; removing double-counted target rings and charging complete aligned continuation rows). Treat the routed ceiling as a **nominal upper bound** (subtract allocation granularity / partial-page slack before fixing a hard production floor):

### At 2,000,000 Aggregate Tokens (8 Live Concurrent Sessions)

| Configuration | Page KV (`GiB/GPU`) | Continuation Row (`MiB/rank`) | Routed Ceiling (8 live only) | Routed Ceiling (`+4` staging rows) | Routed Ceiling (`+16` staging rows*) |
|---|---:|---:|---:|---:|---:|
| **Current packed BF16 draft** | `24.80` | `13.66` | `61.69 GiB` | `61.64 GiB` | `61.48 GiB` |
| **BF16 32K ring (Option A)** | **`15.26`** | `173.03` | **`69.98 GiB`** | **`69.31 GiB`** | **`67.28 GiB`** |
| **Packed FP8 draft (Option B)** | `20.03` | `13.34` | `66.46 GiB` | `66.41 GiB` | `66.25 GiB` |
| **FP8 32K ring (Options A + B)** | **`15.26`** | `93.03` | **`70.61 GiB`** | **`70.24 GiB`** | **`69.15 GiB`** |

### At 1,000,000 Aggregate Tokens (8 Live Concurrent Sessions)

| Configuration | Page KV (`GiB/GPU`) | Routed Ceiling (8 live only) | Routed Ceiling (`+4` staging rows) | Routed Ceiling (`+16` staging rows*) |
|---|---:|---:|---:|---:|
| **Current packed BF16 draft** | `12.40` | `74.09 GiB` | `74.04 GiB` | `73.88 GiB` |
| **BF16 32K ring (Option A)** | **`7.63`** | **`77.61 GiB`** | **`76.94 GiB`** | **`74.91 GiB`** |
| **FP8 32K ring (Options A + B)** | **`7.63`** | **`78.24 GiB`** | **`77.87 GiB`** | **`76.78 GiB`** |

*\*Note on staging rows:* In Helios (`helios/src/runtime_core/memory.rs`), enabling host KV cache offload requests **16 dedicated continuation staging rows** by default at `C=8` (and `0` when host offload is disabled). Because a full-row BF16 ring grows each continuation row from `13.66 MiB` to `173.03 MiB/rank`, budgeting staging rows explicitly is essential: `16` staging rows consume `2.70 GiB/rank` extra (`67.28 GiB` ceiling), whereas clamping staging rows to `4` recovers `2.03 GiB/rank` (`69.31 GiB` ceiling), and an FP8 ring keeps even `16` staging rows at `69.15 GiB`.

---

## 3. Crucial Architecture Tradeoff: Prefix Resume & Continuation Rows

In Hyperflare, a sequence's non-paged continuation state (target sliding-window rings + recurrent/last hidden state) is exposed as one logical row (`contract.py`, `components/paged_maintenance.py`, `ignition/components/state_transfer.py`). Importantly, **DSpark's draft context comes from target hidden-state taps at layers `1, 16, 31, 46, and 61`** — so the target's saved final hidden state alone *cannot* reconstruct DSpark's 32K history after a cold prefix restore.

That creates two clean design options depending on how heavily your deployment snapshots/offloads prefixes:

### Design 1: Full-Row Ring *(Recommended First Prototype — Exact Draft Parity)*
- Bundle the 32,768-token draft ring + its absolute write cursor directly inside the continuation row (`173.03 MiB/rank` in BF16, `93.03 MiB/rank` in FP8).
- **Pros:** Exact draft parity across snapshots, forks, host offload, and restores; zero warm-up penalty on prefix resume.
- **Cons:** Each full snapshot moves `~692 MiB` across 4 ranks (`~372 MiB` in FP8), and a 4 GiB host snapshot buffer holds `23` BF16 rows (`44` FP8 rows) vs `299` today. Clamp dedicated staging rows (e.g., `4` instead of `16` at `C=8`) if VRAM is tight.

### Design 2: Live-Only Ring *(Maximum Snapshot Density)*
- Allocate 32K rings **only** for active live slots (`8 × 160 MiB = 1.25 GiB/rank`), keeping continuation rows tiny (`13.66 MiB/rank`).
- On a cold prefix restore, either:
  1. Restore the 32K draft suffix asynchronously from a separately keyed host ring store (keyed by prefix hash), **or**
  2. Invalidate the draft ring on cold restore (`valid_len = 0`) and run target-only decoding while refilling the draft ring on accepted positions *(note: verify that the non-MTP graph actually writes target taps into the draft ring, since current maintenance code skips draft-prefixed regions when draft state is disabled; a cold 32K window takes up to 32,768 newly accepted tokens to fully refill)*.

---

## 4. Implementation Gotchas (Verified via 150 CPU Index & Wraparound Tests)

We tested the circular indexing math against the recipe's `context_slots` and `stage_paged_tail` helpers across **150 integer-index cases** plus an 8-slot mixed-acceptance & shifted-row restore stress test. Five concrete edge cases to handle up front:

1. **Over-window single-step prefills (`> 32,768` tokens):**
   - Naive `pos % 32768` mapping in a single prefill chunk of `32,769+` tokens produces duplicate write destinations inside the same kernel launch!
   - **Fix:** For any prefill chunk whose length exceeds the ring capacity, write **only the final `32,768`-token suffix** into the ring (or partition writes sequentially in order).
2. **Keep the target page table completely untouched:**
   - Do not mutate or re-index the target model's global page table; add dedicated draft-specific circular read/write helpers keyed by `(slot, abs_pos % ring_len)` with an explicit `valid_len` and `abs_cursor`.
3. **Wraparound in BOTH fused and reference tail staging:**
   - Handle circular boundary splits (`[tail_start .. ring_len)` + `[0 .. head_end)`) in both the fused CUDA kernel path and the PyTorch reference tail-staging path.
4. **Private speculative proposal tails:**
   - Keep unaccepted speculative draft tokens in a private per-slot proposal tail buffer and commit into the shared circular ring **only upon target acceptance** — preventing rejected branches from corrupting valid ring history across wraparound boundaries.
5. **FP8 draft ring (Option B / A+B) is NOT a dtype-only change:**
   - Saving an additional `4.77 GiB` (packed) or `0.63–1.87 GiB` (ring + staging) by quantizing DSpark KV to FP8 requires explicit dequant/cast + scale handling: in the reference tail path, concatenating FP8 cached history with BF16 current K/V fails PyTorch dtype promotion. Verify BF16 ring parity first (exact accepted target tokens across non-aligned prefix hits, wraparound rejections, mixed prefill/decode, and multi-wrap sessions), then benchmark FP8 draft acceptance rate separately.

---

## 5. Data & Reproduction

- Full 48-row sweep (`512K`, `1M`, `2M` aggregate tokens × `{0, 4, 8, 16}` staging rows × `{packed, ring}` × `{BF16, FP8}`): [`data/placement-v2/dspark_ring_kv.csv`](../data/placement-v2/dspark_ring_kv.csv)
- Paired with our NUMA-mirrored CPU MoE findings (`data/placement-v2/numa_step_p95.csv`), this optimization lifts a `4× 96 GiB` EP4 server at **2,000,000 aggregate KV tokens** from a tight `61.5 GiB` routed budget into a comfortable **`67–69 GiB` static routed base + uniform elastic overflow to `76 GiB`** during normal 1–2 user operation.
