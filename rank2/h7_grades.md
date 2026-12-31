# H7 label sensitivity

Run `rank2/cpu.sh python3 -B -m rank2.h7_grades` **inside a CPU allocation** from the repository root. The wrapper provides the private job directory and the existing Python/Arrow environment. The sole output is `$RANK_PRIVATE/h7_grades.json` with aggregate counts, signed contrasts, robustness thresholds and provenance digests. No labels, scores by prompt, IDs, answers, text, per-row statistics or edit locations are saved. Synthetic checks run separately with `python3 -B -m unittest rank2.test_h7_grades -v`.

## Authentication and partial regrading

The analysis matches the archived H7 setup under `generator_stage.py`. It checks the locked disclosure and generator stage hashes, ordered crosswalk, all 1,000 retained IDs from `.bench/rank2/8141592/h7_private.json`, pinned candidate and score sources, the reconstructed raw panel fingerprint, archived panel, repeated-text equivalence, cached scores and displayed dyadic values. IDs join to `math-test` references of kind `math` using the pinned items file. Scoring uses the first cached score for exact repeated texts within a prompt. Candidates retain their original slot multiplicities.

`regrade.grades` receives only raw references and responses. It uses the frozen terminal scalar parser with comma syntax disabled. It requires a scalar reference and unambiguous supported response, accepts exact rational equality, and abstains on ambiguous formats and near matches. This is an independent partial extraction rule using the same references. It provides no verification of reference quality or symbolic equivalence.

- `released` starts at the released grades and permits flips of any distinct prompt–text label.
- `hybrid` replaces covered labels, retains released labels on abstentions, and permits further flips only on abstentions. Its bounds vary every abstention jointly. Both judges always share one label per text.
- `top_rates` measures the mass each judge places on covered answers. `both_top_sets_covered` restricts to prompts whose full top sets can be regraded independently. `contrast_support_covered_nonzero` requires only grades with nonzero coefficients in the full-slate contrast, excluding prompts with identical winner distributions. These are selected subsets. Their scores do not estimate accuracy on uncovered prompts.

## Exact edits to remove either lead

All numeric gaps are fractions of one. Multiply by 100 for percentage points. Positive `full_prm_minus_sky` and positive `auc_sky_minus_prm` jointly express the observed reversal. Both `texts.erase` and `texts.reverse` are minima for the stated positive direction, respectively reaching a gap at most zero or strictly below zero. Zero means the condition already holds. Null means no allowable completion achieves it. Preserve the two distinct orientations.

**Full slate.** Split each judge's winner mass equally across its highest-scoring slots. Sum the PRM-minus-Sky mass over slots of each distinct text to obtain $d_i$. With current binary labels $y_i$, the summed gap is $D=\sum_i d_i y_i$. Flipping label $i$ reduces it by $g_i=(2y_i-1)d_i$. The minimum edit count is the first prefix of positive allowed $g_i$ in descending order whose sum reaches $D$. No smaller set can do better and the selected edits are jointly attainable. With all ties integrated the integer scale is $\mathrm{lcm}(1,\ldots,32)$. The report includes exact mean margins before and at the threshold. Summing positive reductions within each prompt before sorting gives the exact minimum number of affected prompts when all eligible labels there may change.

One text flip costs at most $1/1000$ in mean accuracy difference. Thus even the stated two-decimal 5.46 pp lead on 1,000 prompts requires at least 55 distinct text edits under arbitrary tie patterns. The program computes the exact threshold with the actual winner masses.

**Mixed-question AUC.** For each slot let $r_i$ be Sky's doubled ascending midrank minus PRM's, using half credit for score ties. If the row has $p$ positive slots its AUC difference is
$$
\frac{\sum_i y_i r_i}{2p(32-p)}
$$
for $0<p<32$. The within-pass correction cancels. Collapse both rank differences and multiplicities by text. A row dynamic program processes each distinct text once and keeps the smallest and largest attainable numerator at each edit count and final $p$. Rescale by the least common multiple of all positive denominators. A second dynamic program combines row minima by total edits and tracks whether any mixed row remains. The sign depends only on the summed AUC differences once this count is positive. A pure panel is undefined, separately recorded under `make_undefined`. `sum_before_erase` is the most adverse sum at any smaller cost. These sums are not means.

`dynamic` allows the mixed cohort to change. `same_mixed` fixes each prompt's mixed status. `same_counts` fixes every pass count. Each version takes its own starting labels as the reference. The sharp mean bounds include mandatory mixed rows and, for each possible additional count, the most adverse optional mixed rows. Ratios are compared exactly. No score perturbation, bootstrap, stochastic label model or random grader assumption enters these thresholds.

The edits are adversarial possibilities under binary label consistency. They quantify sensitivity without estimating how many real grades are wrong. The smaller of the two erasure thresholds protects both positive signs up to one fewer edit whenever AUC remains defined.
