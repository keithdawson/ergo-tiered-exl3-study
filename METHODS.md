# Methods, scope and data dictionary

## Rebuild the atlas offline

The standalone `atlas.html` works from disk in browsers with canvas and `DecompressionStream('gzip')`. JavaScript is required. No external fetch, analytics, CDN or font service is used. If the browser restricts clipboard access, Copy view offers a fragment to append to the same file. The fragment omits local paths. A saved view is specific to this version.

From this directory with Python 3.11+ and NumPy 2.x, run:

~~~sh
python -B analyze.py
python -B predict.py
python -B figures.py
python -B build.py
python -B verify.py
~~~

The inputs are existing aggregate files in `data/`. These commands create the routing profiles, summary tables, predictor results, SVGs and HTML. They require no network, GPU, weights or raw text. The report and the historical full-forward intervention summaries in it, including the splice figure, are curated results. They cannot be regenerated from routing aggregates. The build does not rerun the original checkpoint, reconstruct a dataset, or verify a checkpoint's quality.

## Provenance

Routing was captured with [HawkBearPig Ergo EXL3 3.25 bpw](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.25bpw) at revision `7bdc9cac`, through its own quantized residual stream. Its route weights sum to approximately 2√2 at each token/layer. Alternative width overlays compare [3.08 v2](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2/tree/4e6532c07de6f25e4cf09ac5fd71e66265c87825) with two experimental schedules. Pin labels identify the 843 span specialists used in those schedules. Neither the pins nor width overlays change the routing data. The original expert weights and reference evaluations used [Ergo BF16](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/173c7520f36aca27fd694aeb5835c42b1a182827).

The 5.5M-token fit corpus includes 4,319,573 fit tokens and 1,180,427 within-fit holdout tokens. The separate development evaluation has 89 families. Tool calling and reasoning are sparse slices with 10 and 7 contributing families. The two corpora answer different questions. Do not interpret the holdout as a sealed test. No claim is made about production runtime performance.

## Arrays in routing.npz

Read with `numpy.load("data/routing.npz", allow_pickle=False)`. L indexes 63 routed layers **minus one**, E is expert ID 0–255, D is a domain in the saved order, S is split 0 (fit) or 1 (within-fit holdout). Text outputs and atlas display L1–63 and the original zero-based expert IDs. Layer 0 is dense.

| Key | Shape | Meaning |
|---|---|---|
| domains, keep | D | Stable label and priority flag. 38 priority and 52 contrast categories. |
| tokens_split | D × S | Total tokens in each slice. |
| mass | D × L × S × E | Sum of top-eight gate weights. |
| counts | D × L × E | Integer selections across both splits. Sum across experts = eight times domain tokens. |
| tool_mass, tool_tokens | L × S × E, S | Aggregate gate mass on marked tool tokens, and tokens per split. 47,731 + 8,473. |
| u_*, d_* | L × E | Up/down widths for three schemes: Hawk 3.08 v2, v3-385 and the Arms A, B layout (the third key suffix). Bits per weight. |
| pins, ess | L × E | Binary pin and Kish effective sample size of training weights on v3-385. |
| meas_* | 1,282 records | Source, layer (one-based), expert, metric, value and ratio. 1,264 distinct expert-layer cells. |
| e_over_a, primary | L × E | Wave 5B E/A error ratio where measured and primary-cohort indicator. Unmeasured ratios use NaN. |

The page stores normalized pooled gate shares as float64 and selections as uint32. Tool share is computed over all marked tool tokens, independent of the selectors. Route rate is selections / tokens. The default sparse-ratio filter hides lift or pairwise ratios if a required domain selected that expert fewer than ten times. Ratios of zero shares are undefined. The filter is a display convention. Underlying counts remain in the data. Of 1,451,520 cells, 21,848 have zero hits and 55,899 have 1–9. Review small cells before redistribution.

Expert breadth is exp(entropy) of the expert's normalized vector of domain shares using equal domain weights. Per-layer effective experts uses the 256 shares of a single domain. Higher values mean more diffuse routing. The token-weighted baseline pools mass first. The equal-domain baseline averages normalized shares. The atlas lift display uses log₂(A / baseline), while reverse rankings show the unlogged multiple. A minus B is displayed in percentage points. The fixed scale is constant within a metric. Automatic coloring saturates at the 99th percentile of absolute finite values, with the number of clipped cells shown. The data are not clipped. A bit change is Δup + Δdown. A net zero may include an orientation swap.

**CSV views.** The map exports the full layer × expert grid, A/B counts and shares, unrounded fractions, layer-specific width schedules and the three Wave 7 build errors. Undefined or filtered view values are blank. Domain IDs appear in share headers. The unit column describes the view value. Side-by-side uses A as the main value and retains B separately. The depth export uses 63 rows, the matrix export all unordered pairs of the selected section (4,005 for all domains), and the precision export 63 allocation rows with signed routed GiB changes. Other than the explicit split comparisons, these use both fit splits pooled. Reported GiB exclude additional scales, model metadata and native tensors.

## Wave 7 builds

The atlas page no longer displays the measurements, coverage or calibration results from the earlier experiments. Their arrays, tables, figures and analysis scripts remain in this folder.

Three complete builds of the 63 routed layers, evaluated after the routing study above. All three checkpoints are the same total size, 409.70 GiB on disk, within 2 MB of each other. They do not change the routing data.

| Build | Routed widths | Codebook | Dense projections | Routed GiB |
|---|---|---|---|---|
| Arm A | Per-expert layout | mul1 | 6 bits | 383.1 |
| Arm B | Same as A | CPTC E2M5 Q6 L16 | 6 bits | 383.1 |
| Hawk-Match (Arm C) | Hawk 3.08 v2 scheme | mul1 | 6 bits for layers 0–6, then 5 | 385.0 |

`wave7.npz` holds `down_error`, shaped build × layer × expert in the order A, B, C. It is the error value the encoder reports for each down projection, weighted by that build's calibration activations. Each build calibrates on its own quantized upstream layers, so inputs differ between builds. It does not measure the up projection or output fidelity.

`wave7.json` holds development-set KL and top-1 disagreement against BF16 for the three builds and Hawk 3.08 v2, router drift by layer for the three builds, and paired percentile intervals from 30,000 bootstrap draws over 89 families. The intervals are descriptive: many comparisons, one development set and no multiplicity correction. No sealed test data were used. `extract_wave7.py`, outside this folder, regenerates both files from the build records; the offline rebuild needs only the two files.

## Outliers, ordering and reference levels

The Outliers view computes the rate for each domain as hits divided by corpus tokens. All-domain rankings show each expert once, paired with its maximum-rate domain. For expert e and domain d the link score is rate(d,e) minus the unweighted arithmetic mean of the other 89 rates, displayed in percentage points. At a fixed expert this score increases with the selected rate. The generalist modes minimize either the population standard deviation of the 90 rates or their RMS deviation from 8/256. Only the second penalizes an expert that is uniformly rare. The minimum-rate filter applies to the first two modes. The hide controls remove the 30 priority, 34 contrast or 26 language domains from the selector and profile list. Any two sections can be hidden together; one always stays visible. In all-domain rankings they exclude experts whose original peak lies in a hidden section rather than assigning them a new peak. For an explicitly chosen visible domain, all experts remain eligible. Other-domain averages, SD and RMS always use their original comparison sets. Rank ties use layer then expert ID. Peak ties use the saved domain order.

Depth, domain, language and rate conditions precede the rank cutoff (default top 100). Width counters refer to that cohort before the net change filter. Export includes all matching rows, not just the visible page, keeping their original ranks. Pairs are up/down projection widths. Since the projections have equal size, the signed difference in their sum versus Hawk 3.08 v2 determines whether an expert gains or loses storage. Divide that difference by two to get the mean bpw change; each unit of the sum corresponds to 4 MiB in the trellis. A width swap with zero net change is counted separately. Maxima are exploratory and selected from many comparisons.

Matrix rows and columns share the dropdown order. First reserve a section for the 26 language labels, including the eight languages with priority status. The rest comprise 30 priority and 34 contrast domains. Within each group, average-linkage clustering uses mean per-layer Jensen–Shannon divergence over the 63 layers on pooled data. Dynamic programming chooses the leaf order minimizing the sum of adjacent distances subject to this tree. Group membership follows corpus labels, not geographic assumptions. The ordering stays fixed across bands for comparison. See `order.py`. Similar averages do not establish token-level co-activation.

**Uniform model.** Eight distinct experts are drawn uniformly per token. An expert has selection probability 8/256 = 3.125%. With exchangeable gate weights its expected share is 1/256 = 0.390625%. For a perfectly uniform population, effective expert count is 256, any eight have 3.125% mass, the effective domain count is 90, and divergence is zero. Two independent, tie-free random rankings share 32 × 32 / 256 = 4 of their top 32 in expectation. This is a reference for independent rankings, even when the displayed pair is identical. Empirical top-eight concentration will usually exceed the population reference through selection alone.

**Finite-sample divergence.** For two independent samples of n and m tokens, assume equal gate weights, no temporal dependence, and the same uniform eight-of-256 sampling. The share estimate for one expert is its selection frequency divided by eight. Expanding JSD to second order about uniform gives an expected divergence of approximately (256 − 8)/(8 × 8) × (1/n + 1/m) nats. Comparing an identical selection to itself gives exactly zero. This scale reference is not a confidence bound or significance test. Real gate imbalance, token dependence and corpus composition are outside this null model.

## Routing analysis

For normalized shares p and q, Jensen–Shannon divergence = H((p+q)/2) − (H(p)+H(q))/2 with natural logs and 0 log 0 = 0. Range 0–ln 2. Similarity means smaller divergence. Pooled results combine split masses before normalizing. Layer bands are 1–15, 16–31, 32–47, 48–63. Band summaries average layers equally. Peak ties use the lowest layer. The top-32 intersection breaks ties by lower expert ID. Label groupings use names beginning with lang_ or contrast_lang_. The Latin-script sensitivity subset uses cs, da, es, fi, hu, id, it, nl, pl, pt, sv, tr, vi, de and fr. These labels are approximate and do not classify the script of individual tokens.

- `pairs-{fit,holdout,pooled}.csv` lists every unordered pair by band and layer. `pairs.npz` stores the pooled upper triangle in NumPy triu_indices order as float32 for the browser.
- `neighbors.csv` gives the nearest other domain for each band and for all layers. `depth.json` gives curves, peaks and split correlations. The split check computes Pearson correlation across experts at each domain-layer. The two groups are not independent studies.
- The figure includes both pooled and holdout curves. The domain-to-pool statistic is different from pairwise values. No standard errors based on treating 4,005 pairs as independent are used.

## Local sensitivity analysis

- `moves.csv` contains the stratified and targeted earlier 364-expert probes, including repeated projection changes. Ehi and Elo are local reconstruction errors relative to BF16 at those widths. The orientation figure uses only the 288 stratified experts with matched 3/3 cuts. Ratios are medians of matched ratios.
- `protected.csv` holds assistant E at protected P and relaxed X widths for the 758 Wave 4 overlays. For the predictor analysis, log ratios are sign-aligned as lower-precision error over higher-precision error. Analyze the four donor layers separately from recipients. A move may change both projections.
- `measurements.csv` records local metrics by study. A probe ratio is 2/3 versus 3/3; Wave 4's atlas value is the shipped v3-385 baseline, with no ratio. For Wave 5 and 5B, A is ε .01, C is .03, E is .05. Ratios compare means across paired seeds (two for Wave 5, three for 5B). The response view displays (ratio − 1) × 100%. Missing ratios are blank. Never pool local E across different source definitions.
- `weight_stats.csv` contains excess kurtosis, absolute maximum / RMS, input-row norm CV and (Σs²)² / Σs⁴ for singular values s of each BF16 projection. `gram.csv` contains the analogous trace-based effective rank of the routed input Gram and its largest eigenvalue over mean. This diagnostic is only available for calibration response.
- Calibration coverage = (Σw)² / Σw² for w = gate × training token weight on the original 654,216-token v3-385 calibration stream. Local assistant error in the later probes divides gate²-weighted SSE by gate²-weighted BF16 reference energy. Those gate² measurements come from the later studies. The routing atlas itself does not reconstruct token-level gate².
- `predictors.csv` reports exploratory partial correlations and layer-held-out scores. Center within layer × projection × move for earlier probes and layer × move × role for Wave 4. These are within-group deviations, not predictions of an unseen layer mean. Calibration groups are layer band × width. Remove strata with fewer than two observations. Adjust for log pooled traffic. Refit the traffic adjustment in 2,000 bootstrap samples of whole layers. Intervals are descriptive, marginal and uncorrected. Four-layer donor intervals are fragile.
- For calibration prediction, train group intercepts and all slopes on other layers only. Exclude held-out observations with no training group. Increment = (traffic-model SSE − augmented-model SSE) / group-only SSE, evaluated out of fold. For within-layer deviations, the group-only predictor is zero. Feature comparisons use equal observations, unlike the pooled treatment decision. Each primary E/A point is an expert, not a new set of dev families. Reuse of dev families, feature selection, multiple comparisons, and router differences limit generalization.

This research preview omits individual prompts, row identifiers, hidden states and checkpoint weights. The published summary numbers in the draft are developmental evidence. Final model selection, licensing review and independent evaluation remain separate decisions.
