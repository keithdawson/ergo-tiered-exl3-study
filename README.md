# Where the bits matter
### Routing, precision and error propagation in Ergo 1.1T

**Research preview · Release candidate 3**  
[Open the expert atlas](atlas.html) · [Methods and data dictionary](METHODS.md) · [Aggregate tables](data/) · [Vector figures](figures/)

Download `atlas.html` and open it in a recent desktop or mobile browser. It runs offline. The reference router is the quantized 3.25 bpw checkpoint. The views of alternative allocations reuse those routes, so a change of color in the precision overlay is not a prediction of new routing.

## Start with one expert

In layer 23, expert 193 received **6.46%** of all gate mass on agentic tool-use tokens but only **0.18%** on fiction. It was selected for 223,853 of 451,833 tool-use tokens and 786 of 36,002 fiction tokens. A token can select eight experts. Selection frequency and the fraction of routing weight are two different measurements.

Is this a dedicated tool expert? The same expert also received more than 3% of the routing weight on engineering and chemistry. The atlas lets you inspect all 90 domains for each of 16,128 experts. An expert ID has meaning only inside its layer.

Try these paths:

1. **Atlas.** Start on the tool-use versus fiction preset. Switch from signed difference to side by side. Pick an expert and compare its rankings by share and route rate. Select a domain in the ranking to make it domain A.
2. **Domain matrix.** Choose Python. Across all layers, its nearest domain is C++ (mean divergence .0631 nats, about 19.7 common experts out of each top 32). Other nearest pairs include Ghidra → low-level systems and FPGA → HDL. Change depth to see whether the same neighbor survives. The ordering is directional because each domain chooses its own nearest neighbor.
3. **Depth.** Choose Japanese / French. Their routing distributions diverge most at layer 63. Compare that trajectory with CUDA kernels / cooking, which peaks at layer 23.
4. **Precision.** Compare the three Wave 7 builds, then see which experts Arms A and B change against the 3.08 v2 reference.

Sections 2–4 below report earlier experiments that the atlas page no longer displays. Their tables and figures are in this folder.

## Specialists and generalists

Open **Outliers** to rank all 16,128 experts by how much more often a domain selects them than the other 89 domains do on average. The ranking uses selection probabilities, not gate mass. Use the minimum-rate filter for 30% or 40% coverage, or switch to the closest-to-uniform view.

| Domain | Expert | Tokens selecting it | Selection rate | Other domains, mean | Gate share on fit / holdout |
|---|---|---:|---:|---:|---:|
| Rust embedded | L41 e122 | 49,479 / 51,121 | 96.79% | 0.32% | 32.21% / 33.43% |
| Hungarian | L1 e181 | 27,808 / 28,888 | 96.26% | 3.07% | 20.60% / 17.43% |
| French | L58 e56 | 61,164 / 62,685 | 97.57% | 0.66% | 19.72% / 19.66% |
| STEM | L5 e54 | 10,600 / 245,345 | 4.32% | 3.04% | 0.97% / 0.96% |

The first three are extreme examples chosen after inspecting all the data. L5 e54 has the smallest RMS distance to a uniform 3.125% rate across the 90 domains. STEM is its highest-rate domain. Separate split gate shares offer a stability check, but split-specific selection rates are unavailable. Rust embedded includes all tokens in that corpus category. These results do not show that an expert is exclusive to a programming language or to Hungarian vocabulary.

**Domain matrix** groups Priority, Contrast and Languages using average-linkage clustering within each section. For a labeled close-up, choose a matrix section. The dropdowns follow the identical ordering. Korean, Japanese and Chinese are adjacent, as are Swedish, Norwegian and Danish. Similarity is measured from aggregate activation profiles and does not describe shared individual tokens.

### Did the allocation preserve highly specialized experts?

Rank experts by their largest selection-rate gap versus the other 89 domains. In the first 100, 87 peak on a language-labeled domain. Every net cut in this group affects a language-led expert. Removing language-led rows and taking a fresh top 100 changes the picture.

| Highest 100 gaps | Fewer bits than Hawk | More bits | Unchanged |
|---|---:|---:|---:|
| All domains · v3-385 | 16 | 4 | 80 |
| All domains · Arms A, B | 22 | 4 | 74 |
| Non-language peaks · v3-385 | 1 | 28 | 71 |
| Non-language peaks · Arms A, B | 3 | 28 | 69 |

The three Arms A, B cuts in the second ranking peak on Finance (L10 e156, L57 e61, L37 e253). Rust embedded L41 e122 moves from 3/3 in Hawk to 4/3 in v3-385 and 4/4 in Arms A and B. Hungarian L1 e181 moves from 2/3 to 2/2 in both candidates. The ranking is descriptive. It cannot establish that any individual width change caused a difference in downstream quality. Choose **Hide languages** in Outliers and change the cutoff to explore sensitivity.

## 1. Separation depends on which domains you compare

We examined the 4,005 unordered pairs among 90 domains across 63 routed layers. For each pair, we found the layer maximizing Jensen–Shannon divergence of normalized gate mass. Across the corpus, the average of per-layer median divergences from the pooled router distribution is largest in layers 32–47. The language-labeled subset has a different profile.

![Routing divergence by depth](figures/depth.svg)

| Pair group | Peak in last 16 layers, pooled | Within-fit holdout alone |
|---|---:|---:|
| Two language-labeled domains | 276 / 325 (84.9%) | 226 / 325 (69.5%) |
| Two other domains | 34 / 2,016 (1.7%) | 29 / 2,016 (1.4%) |
| One of each | 1,447 / 1,664 (87.0%) | 1,289 / 1,664 (77.5%) |
| Two Latin-script language labels, subset | 84 / 120 (70.0%) | 66 / 120 (55.0%) |
| Two language labels with similar token counts | 153 / 181 (84.5%) | 126 / 181 (69.6%) |
| Two other labels with similar token counts | 33 / 822 (4.0%) | 27 / 822 (3.3%) |

The language-pair median curve peaks at L63 on both fit and holdout. The other pairs' median peaks at L26 on fit and L40 on holdout. The within-fit holdout is smaller, and pooling includes it. The pairs share domains. These descriptive counts should not be treated as independent statistical trials.

The mixed group also separates late. That makes a corpus-source explanation worth taking seriously. The language-labeled rows may differ from other rows in script, instruction format, source or token frequencies. A language label is a corpus category, not a verified property of each token. The Latin-script subset is a label-based sensitivity check. The similar-size subset requires that the larger pooled token count be no more than 1.5 times the smaller. Neither controls text content. A causal test would use parallel translations of the same prompts and balanced formatting.

Explore [all pooled pairs](data/pairs-pooled.csv), [fit only](data/pairs-fit.csv), [within-fit holdout only](data/pairs-holdout.csv) and [nearest domains by band](data/neighbors.csv).

## 2. Which projection loses more from a one-bit cut?

![Within-expert precision sensitivity](figures/orientation.svg)

The local error cost depends strongly on depth and projection. In the stratified subset, the median ratio of up-cut damage to down-cut damage was **0.12×** early, **0.60×** in the next band and **1.52×** late. Every comparison starts from a 3/3 expert. The paired ratio differs from dividing the two displayed medians. These measurements concern local reconstruction at fixed inputs. They do not establish how much early precision can safely be sold across an entire model.

We also asked which experts within the same layer and move suffer more. We measured 2,192 one-bit moves on 364 experts in an earlier probe and 758 paired expert interventions in a separate late-layer study. Among 50 exploratory feature/outcome checks, the largest absolute partial correlation was .125 and the best incremental within-group prediction score on held-out layers was .0113. Neither domain breadth nor the weight statistics tested supplied a strong general rule for assigning precision. Effective calibration coverage was available for the late study. Activation concentration was tested for calibration response only.

The samples were chosen for particular interventions. Weak predictive results here do not establish that all experts tolerate the same quantization or that other predictors cannot work.

## 3. Coverage helps identify who benefits from calibration

![Calibration response and coverage](figures/calibration.svg)

In a new 96-expert panel selected without dev statistics, increasing the affinity background coefficient from .01 to .05 reduced band-weighted pooled local assistant error by **1.97%**. The 32 additional specialists were evaluated separately. Widths stayed fixed. The treatment changes how much background activation information enters the expert fit.

The raw median error reduction was 4.13% in the 19 primary experts below 8,192 effective samples and 1.58% in the other 77. The threshold is descriptive. After accounting for log traffic, depth band and width, log coverage correlated **+.573** with log treated-to-baseline error (layer-bootstrap interval +.424 to +.710, 93 supported experts across 54 layers). A positive slope here means less benefit at greater coverage.

Holding out entire layers, adding coverage reduced prediction squared error by .240 of the group-only baseline error. This is a property of the predictor. It is **not** a 24% gain in model quality. Treatment selection and these analyses used development data. Output KL for this change has not been established.

## 4. Local improvements can vanish downstream

![Wave 4 output fidelity](figures/splice.svg)

An allocation study proposed cutting precision at layers 35, 36, 38 and 40 to fund upgrades elsewhere. A byte-matched intervention covered 758 experts and 40.4% of that proposed transfer. For the recipients, the median local error reduction was about 54%. The upgrades alone changed assistant KL by −0.000001 with a 95% interval of [−0.000208, +0.000185]. The combined intervention changed it by +0.000133 [−0.000038, +0.000359]. Neither primary contrast passed the prespecified advancement rule. One alternate seed at fixed widths moved assistant KL by +0.000096. This is a control observation, not a universal noise floor.

In a separate sequential build comparison, v3-385 used 18 GiB **less** routed payload than 3.25. A prefix splice on the 3.25 background accounted for +0.000349 of the +0.000415 assistant KL gap. That splice changes L0–31 jointly. It cannot assign the difference to L1–15 or to any particular expert.

## 5. Three further builds (Wave 7)

All three are the same total size. Arms A and B share one per-expert width layout with 6-bit dense projections, B with a different trellis codebook. Hawk-Match (Arm C) uses the Hawk 3.08 v2 widths. All share one build pipeline. Assistant-token KL against BF16 on the development set was 0.010709 for A, 0.011030 for B and 0.011595 for C, with 95% intervals for the relative difference of +3.0% [−1.4, +9.4] for B vs A and +8.3% [+3.1, +16.4] for C vs A. C vs A changes dense widths as well as routed ones, so it does not isolate per-expert targeting.

At identical widths the build pipeline still mattered: C was above the published Hawk 3.08 v2 (+6.7% [+1.9, +13.1]).

Across individual experts the new codebook lowered down-projection encoder error for 97.5% of them, by a median of 2.7%, without a resolved gain in output KL. The Precision page has the tables, and the atlas map views "Wave 7 build error" and "Wave 7 error ratio" show every expert.

## Scope of this preview

This bundle includes aggregate research data, source code for the atlas and analyses, and the study narrative. No model weights, prompts, hidden states, token sequences or production runtime are included. The routing and predictor tables can be regenerated offline. Historical full-model results are reported summaries. See [Methods](METHODS.md) for provenance and reproduction limits.
