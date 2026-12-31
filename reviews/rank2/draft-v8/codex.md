# What Pairwise Leaderboards Reveal About Best-of-\(K\) and How to Certify a Winner at an Unreported Budget

The paper claims that even exhaustive balanced pairwise evaluations identify remarkably little about best-of-\(K\) selection, but that appropriately placed selection-accuracy measurements can provide rigorous guarantees at unreported budgets.

## Summary

The paper studies reward models ranking fixed pools of graded responses, with candidates sampled uniformly without replacement. Its first contribution is an identification theorem: under strict rankings and fixed binary grade counts, indexed totals for every balanced pairing identify the circular grade order of each row and the aggregate number of passing wins. Among best-of-\(K\) accuracies, only \(F_1\) and \(F_2\) are universally identified.

The second contribution is a recovery framework based on the mean grade at each rank. The authors derive conditional accuracy intervals, minimax decision guarantees, and optimal locations for reporting a limited number of rounded measurements. They illustrate the distinction between identification and estimation using GPQA, audit two published tables, and evaluate alternative reporting grids on archived model outputs. They separately investigate prompt-sampling uncertainty and the practical consequences of choosing judges using different evaluation objectives.

This is an unusually substantive evaluation-methodology paper. Its strongest results concern what can be inferred logically from a report, rather than how frequently existing evaluation practices select the wrong model.

## Strongest contributions

**1. The identification result is surprising, precise, and convincing.** Theorem 1 (p. 2, Appendix C) goes considerably beyond exhibiting two rankings with the same pair accuracy. It characterizes *all* identifiable averages of functions of the binary grade sequence, even when the reader receives the indexed total of every balanced matching and pooled score multisets.

I checked both directions of the argument. Opponent exchanges expose differences of comparison-matrix entries, whose sums modulo \(N\) recover the relative failure counts preceding passes. The two-row score exchange then forces a common increment for rotations starting with each grade. The identity \(Pd_1+Nd_0=0\) makes subtraction of a multiple of \(C\) sufficient to obtain rotation invariance. The argument for affine rank weights also follows. The distinction between this observation model and observing every individual comparison is essential and correctly maintained.

The per-question construction in Appendix B.1 is particularly effective: even removing cancellation across questions does not generally identify which questions are solved.

**2. The positive results are as interesting as the impossibility results.** Equation (1) is established machinery, as the paper acknowledges. The contribution is using its structure to obtain useful certificates, including extrapolation with an explicit remainder, conditional linear-programming bounds, and optimal reporting designs.

Appendix G's centered optimal-recovery argument is sound on inspection. Importantly, the authors justify the decision lower bound on common balanced binary pools rather than treating arbitrary independent real-valued profiles as automatically realizable. The randomized upper bound also checks out. Appendix H's common signed extremizer and parity argument give a credible analytic basis for the exact-observation ordering lemma; the separate treatment of rounding avoids an unjustified extension of that lemma.

**3. The empirical presentation distinguishes possibility from prevalence unusually well.** The contrast between adversarial GPQA rematching and the approximately \(1.4\)-per-million random overtake probability is valuable. So are the negative translation replication, the successful interpolation baselines, the roster sensitivity of IFEval, and the unsuccessful prespecified call-allocation experiment. These substantially improve the credibility of the paper.

Regarding novelty, the closest precedent I know with confidence is Krichene and Rendle (2020) on inconsistencies of sampled recommendation metrics. The present characterization under exhaustive indexed pairing is substantially more specific and, to my knowledge, new. The distinction from ROC-based fresh-draw analyses and ordinary AUC observations in §7 is convincing as described, although I cannot independently assess priority against all the cited recent 2026 papers.

## Most decisive check from the supplied material

The GPQA late-column certificate can be checked essentially independently of the computational experiments.

From Equation (1), at \(T=32\),

\[
2F_{31}-F_{30}-F_{32}=\frac{x_2-x_3}{496}.
\]

Consequently, with the stated rounding convention, the maximum error per judge is

\[
100/496+3(0.005)=0.216613\text{ pp}.
\]

The supplied `verified_three.json` gives all 13 printed triples. The two leading extrapolations from columns 30 and 31 are indeed 48.15 and 47.46, with the remaining competitors below them. The guaranteed lead is therefore

\[
0.69-2(0.216613)=0.256774\text{ pp},
\]

consistent with §4.1. Including column 29 gives the stated three-column remainder and a guaranteed lead of \(0.579677\) pp.

The opposite-winner arithmetic is also consistent: both constructed margins are \(100(11.5/512)=2.24609375\) pp. The supplied verification code checks disjoint exchanges, frozen slots, preservation of the score law and pairwise contributions, and rounded curves using rational arithmetic. I could inspect that logic and the reported receipts, but not reconstruct the exchanges from the underlying archive.

This combination of a constructive ambiguity and an independently checkable positive certificate is the paper's most persuasive result.

## Priority-ordered weaknesses

### 1. Moderate — The practical advantage of minimax placement over simpler spacing remains incompletely isolated

Theorem 3 optimizes worst-case absolute reconstruction error under a particular disclosure model. The empirical headline instead concerns the number of certified winners, a different, data-dependent objective.

Table 2 already shows that simply spacing five columns more evenly recovers much of the improvement on M1 and M7: certification counts rise from 20 to 25 under Even, versus 28 and 29 under Design. The broader retrospective comparison in §6.2 reports Powers versus Design, but not Even under the same common-omission convention.

The strongest alternative explanation is therefore that the practical benefit comes largely from avoiding the long interval between 16 and 32, rather than from the exact minimax locations. This does not undermine the optimality theorem. It limits the empirical case for recommending those particular locations over simpler alternatives.

**Requested revision:** Compare Powers, Even and Design on the budgets omitted by all three, reporting per-panel gains and losses. This requires no new model evaluations. It would clarify how much of the observed improvement warrants the more elaborate design calculation.

### 2. Moderate — The main empirical gain is in certification, not demonstrated decision quality

The distinction is acknowledged throughout the manuscript, but deserves more prominence in the practitioner-facing discussion.

Appendix K and Table 3 support the reported experimental-unit counts: I obtain 589 unordered judge pairs and 64 crossings, and the omission count is \(11(26)+4(57)+1=515\). The 242 common omissions are also consistent with the two five-column grids.

However, only 58 of the 515 measured leads exceed the simultaneous paired prompt band. Among the 242 common omissions, only 51 do so. Since Powers leaves 18 of those 51 unresolved, at most 18 of the net increase of 55 strict certificates can come from this above-band group. Thus **at least 37 of the net additional certificates concern measured leads within the prompt band**. The stronger count requiring a guaranteed lead above that band rises only from two to fifteen, concentrated in three panels.

This is still useful evidence for report auditing. It is much weaker evidence for changing model-selection practice. Moreover, the stable leaders in the masked panels make successful interpolation rather unsurprising.

The paper should present the finite-table and prompt-robust gains together in its summary of practical results. I would not require a positive transfer result for acceptance.

### 3. Moderate — Several important exact computational claims remain conditional on unavailable certificates

Appendix H provides a substantial analytic argument and describes a feasible verification strategy. Nevertheless, the finite partition witnesses, rational predictors and independent checker for the grid search were not included in the supplied excerpt. In particular, the ten-column optimum at \(T=64\) exceeds the claimed threshold by only \(0.000428\) pp. Exact arithmetic is appropriate here, and the numerical proof matters.

Similarly, the published-table audits depend on inputs and witnesses not enclosed here. Appendix I explains the five-level argument well, including the threshold decomposition and use of the median tie frequency, but I could not verify its numerical margins or the two synthetic panels at \(K=3\).

This is a limitation of what I could verify, not evidence that these results are wrong. Successful independent replay of the described certificates would materially strengthen my assessment.

### 4. Minor — The suggested fallback and the supplied auditor are not fully aligned

Lines 493–500 recommend interpolation when a choice is unavoidable after an uninformative report. However, `table_audit.py`'s `choose` minimizes box regret and resolves equal costs by model name. Its Markdown output describes the abstention-row candidate as the forced-choice fallback. With completely vacuous intervals this reproduces precisely the alphabetical behavior criticized in the WMT example.

The certification remains valid. The issue is the operational recommendation. The auditor should distinguish its certified decision, its minimax candidate, and any heuristic fallback.

## Questions for the authors

1. How many of the retrospective strict certifications gained by Design remain gains over Even, and on which panels?
2. On M1 and M7, would providing the pass-count histogram in addition to the short table materially change the comparison? Appendix J addresses this information under monotonicity and exact \(F_1,F_2\), rather than under the reporting grids used in §6.2. This would help distinguish information lost through column placement from information lost through the unrestricted profile relaxation.
3. Do the complete grid certificates independently verify uniqueness as well as the threshold inequalities, including every partition leaf at \(T=64\)?
4. Is the intended forced-choice policy in the released auditor the prespecified experimental rule or the revised recommendation following the WMT failure?

## Limitations and ethical considerations

The limitations section is appropriately candid about fixed scores, uniform sampling without replacement, arbitrary score movements, overlapping model families, and approximate bootstrap inference. The paper should retain these qualifications. In particular, neither adversarial rematching nor extreme score swaps establish misconduct or model instability in the named systems.

The main ethical concern is misuse of hypothetical leaderboard reversals as allegations about actual evaluations. The current separation of archived results from constructed alternatives largely mitigates this risk. The language-variation audit should likewise remain a conditional statement about the supplied evaluation protocol, not a general population-level fairness conclusion.

## Reproducibility

The enclosed code is unusually helpful. The GPQA checkers use pinned inputs, explicitly handle repeated texts and score errors, and separate witness verification from search. The general auditor checks primal attainment and dual bounds; the lighter masked-table checker appropriately makes weaker conditional claims. `gaps.py` confirms the intended counting logic but consumes precomputed summaries.

I did not execute code or access external inputs. The full design certificates, underlying census summaries, publication data, bootstrap draws and analysis-lock history were unavailable for independent verification. Appendix N clearly distinguishes most of these dependencies.

## Scores and recommendation

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Strong analytic arguments and carefully scoped guarantees; some substantial computational proofs remain independently unchecked. |
| Excitement | **4.5/5** | The circular identification theorem and contrast between early ambiguity and late certification are memorable and technically interesting. |
| Overall | **4/5** | Conference-quality contribution with meaningful theory, useful auditing methods and unusually honest empirical controls. |
| Confidence | **4/5** | High confidence in the principal analytic results; less certainty about exhaustive numerical verification and recent-work priority. |
| Reproducibility | **4/5** | Excellent verification architecture and documentation, subject to availability of the complete referenced package and public inputs. |

**Current recommendation: Accept at conference level.** The theoretical contribution stands independently of the relatively modest demonstrated improvement in practical decisions.

**Potential after revision:** Borderline award consideration if the computational certificates are independently confirmed and the empirical advantage over simpler reporting grids is more clearly established.

**Oral presentation potential:** High. The four-answer example, circular-order theorem and GPQA extrapolation certificate form an unusually accessible narrative connecting a nontrivial mathematical result to a concrete NLP evaluation problem.
