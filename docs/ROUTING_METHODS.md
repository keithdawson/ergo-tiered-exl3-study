# Reading the routing results

## Long-context study (v2)

The completed run covered 5,500,000 fit tokens, 2,966 rows and 90 domains. The routing audit verified eight distinct expert IDs per token, valid weights and matching domain aggregates in all 63 routed layers. The original pack scored 2.8012 perplexity over 5,497,034 next-token targets on these fit rows. Corpus composition affects perplexity. Comparing that value with the pilot does not measure an improvement in the model.

We applied the pilot's retrospective split and scoring method below to **fit rows only**. Of 1,180,427 tokens on the held-out side, 848,595 came from 38 keep and protected domains. Tool calls account for 8,473 marked tokens there, out of 56,204 across both sides. The other 52 domains are contrast subjects and languages. The retrospective split operates on rows, so related documents can cross it. The 413 separately reserved evaluation rows (877,611 tokens) did not enter routing, selection or scoring. Use those for a future comparison of frozen models.

The [v2 archive](../data/routing/v2/routes.npz) follows the pilot schema with 90 domain slots instead of 25. Run `python analyze.py --input results/v2/routes.npz` or `python plot.py --study v2`. The fit baseline and both CSVs are under results/v2.

### I/O handoff

After layer 35 chunk 9, the runner switched from serial state I/O to overlapping host reads and writes. Five completed chunks (324,469 tokens) replayed into separate scratch files matched the original expert IDs, weights and FP32 states exactly. The four warm chunk intervals averaged 6.775 seconds before and 4.567 seconds during replay. This small paired timing check excludes startup and cannot predict whole-run speedup. [Runner details](ROUTING_RECIPES.md#overlap-cpu-state-io)

## Pilot (v1)

## What the router recorded

The pilot streamed the 64-layer Ergo pack on one RTX 4090 with 24 GB VRAM. Model layer 0 is dense. Each of model layers 1–63 selects eight of 256 routed experts per token. The shared expert is outside this ranking. The stream uses reconstructed EXL3 matrices and an FP32 residual buffer. Expert IDs and weights were recorded as uint8 and float16. Packed bytes and total GPU residency are different measurements.

The [pilot manifest](../data/routing/v1/manifest.json) describes 18 keep domains, one protected format domain and six contrast domains. Analysis combines protected formats with keep domains. These labels describe this particular workload. A high contrast-domain score does not imply that a particular expert stores a language or a subject.

## Split, ranking and weighting

1. Start with rows in state order, sorted by decreasing token length then ID. Shuffle each domain with one NumPy default_rng seeded with 1212, visiting the sorted keep domains first, then sorted contrast domains. Hold out shuffled positions 0, 5, 10 and so on. The pilot split is retrospective. Similar tasks and templates can occur on both sides.
2. At each routed layer, sum gate weights by domain and expert on the remaining rows. Divide by that domain's total gate weight at that layer. Every domain now has a distribution over 256 experts.
3. Score an expert by its **maximum** share across keep domains. Select the lowest N scores at each layer. Stable sorting breaks ties by ascending expert ID. Contrast domains have no role in choosing the experts.
4. On held-out rows, sum the selected experts' shares, then average equally across layers and domains. A domain with many tokens gets the same weight as a smaller domain. Tool-call results instead pool marked tokens within each layer and average across layers. The marked subset overlaps the keep rows.
5. A uniformly random set of N experts has expected exposure N/256 by linearity, independent of gate distribution. This is an analytical reference.

The pilot held out 154,450 keep-domain tokens. Only **2,098** of those were within tool-call delimiters, including the delimiters themselves. This excludes tool outputs and ordinary assistant prose. The tool column is descriptive and too small to establish a reliable performance gap. Across all rows there were 9,706 marked tokens. That explains why the earlier all-row estimate at 64 experts was 9.49% and the held-out figure is 9.46%.

## Inspect the data

Load [routes.npz](../data/routing/v1/routes.npz) with NumPy and allow_pickle=False. It contains numeric arrays and Unicode domain names. There are no token IDs, prompts, model matrices or per-token routes.

| Field | Shape | Meaning |
|---|---|---|
| domains, keep | 25 each | Sorted labels and keep indicator |
| mass | 63 × 25 × 2 × 256 | Summed gate weights by layer, domain, split, expert |
| tokens | 25 × 2 | Number of tokens in each split |
| tool_mass | 63 × 2 × 256 | Gate weights from keep-domain tool spans |
| tool_tokens | 2 | Number of marked tokens |

Split index 0 is ranking, 1 is held out. Array layer index 0 means model layer 1. The full-sample columns in summary.csv use the union of both partitions for selection and measurement, rounding summed weights to four decimals to reproduce the original export. The held-out columns use unrounded sums. All CSV exposures are fractions. Rebuild the figure with Matplotlib and `python plot.py`.

## What this cannot establish

The baseline perplexity of 6.263 covers 929,412 next-token targets in the original routing corpus. It includes prompts and other context and is not a teacher KL measurement. Different batches can produce different expert IDs. On 24 overlapping rows, mean top-eight set overlap was 92.14% across layers and 85.84% at layer 63. The same 64-expert selections received 11.752% and 11.756% of routing weight on that subset in the two runs. This is a repeatability check, not validation against BF16.

A 64-expert fixed tail at (2,2) would remove approximately 37.75 GiB of trellis bits from this pack. One bit on an 8192 × 4096 matrix costs 4 MiB. Across 63 layers the starting up and down widths sum to 151 bits above the (2,2) floor for one expert per layer. Thus 64 × 151 × 4 MiB = 37.75 GiB. Subtracting this from 458,534,715,380 checkpoint bytes gives about 418.00 decimal GB if all other storage stays fixed. This excludes runtime repacking, changes to dense precision, KV cache and working memory.

## Future comparisons

Keep an untouched model baseline and an independent teacher where possible. Hold application prompts, tokenizer, template and assistant masks fixed. For KL use the same teacher-forced positions and report the direction KL(teacher || candidate) in nats per token. Separate 1–512, 513–2048, 2049–4096 and 4097–8192. Report counts per bucket. For uncertainty resample sessions or source groups, since tokens from one session are correlated. Compare equal-byte candidates and test actual generations alongside teacher-forced metrics.
