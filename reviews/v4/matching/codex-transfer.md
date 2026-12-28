# Same Expected Scores, Different Winners: How Dependence Changes Model Rankings

The paper demonstrates that preserving every local evaluation distribution and every model’s expected score need not preserve the usual winner, even when the complete distribution within each question is fixed.

## Overall assessment of the revision

**The new results substantially strengthen the paper.** The most interesting addition is not that the original coin transfers reasonably well under numerical changes. It is the contrast between the fragility of distributions optimized for strict first place and the robustness of distributions optimized for a positive margin.

I find the exact-range argument mathematically convincing, conditional on the supplied measurements and certificates. I found one genuine defect in a verification routine, but it does not invalidate the reported float16 result. The principal remaining concern is the independence and completeness of the verification connecting neural measurements to combinatorial conclusions.

This is a static review. I inspected the supplied programs and numerical records but did not execute them, access the public archive, or inspect the raw reward vectors.

## 1. Does the exact-range argument work?

### Universal upper bound: yes

Let \(H\) denote strict first place under the original grades, and let \(X_i\) be the original gap against Athene on question \(i\).

The equality conditions in Equation 2 (original manuscript, pp. 3–4) are stronger than merely requiring the total winning gap to equal one. For every maximizing distribution, almost surely,

\[
\begin{aligned}
H &: \quad X_i\ge c_i\ \forall i,\qquad \sum_i X_i=1,\\
H^c &: \quad X_i\le c_i\ \forall i.
\end{aligned}
\]

Consequently, all mass strictly above a question’s cutoff must enter \(H\), and none strictly below it can enter. Only the allocation at the cutoff remains discretionary.

The supplied question certificate gives

\[
p=\frac{6,625,399/37,800}{218}
=\frac{6,625,399}{8,240,400}.
\]

Question 76 has eight positive-gap options among twelve. Since \(p>8/12\), its cutoff is zero. All six affected options have strictly positive original gaps. Thus their entire reference mass, \(6/12\), occurs on \(H\), **regardless of how an optimizer handles cutoff ties**.

Because every replay change is adverse, each such occurrence destroys a strict win and no original loss becomes a win. Therefore,

\[
\Pr(H_{\mathrm{replay}})
\le p-\frac12
=\frac{2,505,199}{8,240,400}
\approx30.4014\%.
\]

This is the most decisive check available from the supplied text. It establishes a substantial result independently of the more elaborate endpoint construction.

### Endpoint masses: correct

I reconstructed the four masses from `regrade/counts.json`. Under proportional cutoff allocation, the unconditional masses of affected options assigned to \(H\) are:

| Question | Cutoff | Unconditional affected mass in \(H\) |
|---|---:|---:|
| 76 | 0 | \(1/2\) |
| 205 | −8 | \(4/25+(p-14/25)/9\) |
| 207 | −1 | \(13/90+(p-7/10)/5\) |
| 299 | 2 | \(p/3\) |

These agree with the reported fractions.

For example, question 205 has 3,600 options, of which 2,016 are strictly above the cutoff. There are 576 affected options above the cutoff and 144 affected among 1,296 cutoff options. This gives exactly the second expression.

The masses sum to approximately 1.12, exceeding \(p\), and their maximum is \(1/2\). Conditional on \(H\), the corresponding probabilities are these masses **divided by \(p\)**. Hence nesting gives union probability \(1/(2p)\), while circular placement gives union probability one. Multiplying the surviving probabilities by \(p\) produces precisely the claimed endpoints.

`loss_range.intervals` uses the correctly normalized quantities. I find no conditional/unconditional error.

Importantly, proportional tie allocation is an existence choice for constructing these endpoints, not a necessary property of every optimizer. The universal upper bound does not depend on it.

### Can the reserve argument preserve the four-unit law?

**Yes.** This was the step I considered most vulnerable, but the construction survives scrutiny.

The four-question tuple must be treated as one finite categorical variable whose atoms are complete tuples of options, with their specified joint probabilities. The vertex argument preserves the entire vector of atom probabilities in expectation, not merely its expected contrasts. Subsequent elimination preserves previously extinguished support coordinates.

For any rival \(j\), the grouped variable satisfies

\[
\operatorname{range}\left(\sum_{i\in F}g_{ij}\right)
\le \sum_{i\in F}\operatorname{range}(g_{ij}),
\]

without requiring independence within \(F\). Its mean is fixed by the four marginals.

The supplied counts independently yield binding-coordinate widths \(2,2,3,0\), totaling seven. The reported reserve capacity is

\[
\frac{46,601,528}{6,625,399}>7.
\]

The smallest reported competing-coordinate surplus is approximately 0.7393. The reserve excludes all four affected questions.

I also checked the strict-versus-weak inequality in the ordered rounding argument. When a released coordinate suffers positive loss, that loss is strictly smaller than the corresponding sum of support widths. Combined with integer final margins, the \(k-1+D_j(r)\) condition is sufficient. The final binary reserve correction is valid because its adjusted probabilities have an integer sum and preserve the original probabilities in expectation.

I therefore accept the range theorem **conditional on the reported reserve inputs**. I cannot independently reconstruct all eleven competing-coordinate widths and slacks without the original option tables.

### Positive-margin results

The transfer implications follow provided the reported perturbation extrema and low-branch ceilings are correct.

| Original objective | Worst adverse change | Guaranteed surviving lead | Reported surviving probability |
|---|---:|---:|---:|
| 13, float16 | 4 | 9 | 75.97% |
| 26, bfloat16 | 20 | 6 | 71.21% |
| 52, float16 | 4 | 48 | 61.41% |
| 52, bfloat16 | 20 | 32 | 61.41% |

The supplied bfloat16 low-branch ceilings of −153 and −81 exclude additional winning files for the latter relevant objectives. The exact probabilities are the original rational optima; the displayed percentages are rounded.

These are stronger statements than successful replay of one selected optimizer. They concern **every** optimizer of the specified original objective.

## 2. Verification and reproducibility

### A real verification defect

In `audit_loss.explore`, the condition

```python
if result["best_loss"] >= 0 and best_low < 1 and k == 1:
```

is insufficient to justify subtracting `forced` from \(p\).

`best_loss` is the sum of the minimum losses across units. Its nonnegativity establishes that no complete file experiences a net gain. It does **not** establish that a file containing a particular adverse event suffers a strictly positive net loss.

A counterexample is to append two deterministic units to a valid original instance, each contributing zero original gap. On replay, one always loses one credit and the other always gains one. Every total is unchanged. Nevertheless, `best_loss` is zero and the first unit forces an apparent adverse-event mass of \(p\). The routine could report a strict upper bound of zero when the true probability remains \(p\).

The appropriate sufficient check here is that every local loss is nonnegative, or a separate proof that the identified adverse event forces positive total loss.

**This does not overturn the submitted float16 result.** The supplied histograms contain only zero and one, all 40 changed occurrences are adverse, and `audit_range.py` separately checks the binary-loss condition.

### What the two paths actually establish

The separation between `tight.py`/`loss_range.py` and `audit_question.py`/`audit_range.py` is meaningful. The latter reconstructs conditional means, reserve capacities, widths and release inequalities without relying on the reserve-search implementation. The exhaustive record also accounts consistently for all 18,225 cases, with 14,463 certified and 18 attainable but uncertified. Those false negatives are compatible with a sufficient criterion.

The supplied transfer and audit records contain matching reward-vector digests for all three measurements. The compressed and directly enumerated calculations also agree on the reported loss extrema and relevant ceilings. From the affected row histograms I independently recover the float16 mean loss,

\[
\frac12+\frac15+\frac15+\frac13=\frac{37}{30}.
\]

However, there are two remaining dependencies:

- Both replay paths ultimately interpret an ordered reward vector through a particular ordering of distinct prompt/response texts. Matching vector hashes establish the identity of the vector, not the correctness of that association.
- `audit_question.own_coin` independently calculates the original question coin. The supplied fresh-score audit establishes perturbation properties, but does not independently calculate every frozen and refitted coin probability. Those probabilities still principally rely on `frozen_coin.py` and its imported routines.

I inspected the latter calculation and found the feature selection, multiplicity weighting, conditional convolution and simultaneous-event bounds appropriate. Its outputs support the stated rounding, including the float16 question probability of approximately 48.49955%.

### The falsification test I would require

Independently reconstruct the association between each displayed occurrence and its **actual encoded input**, then compare keyed rewards rather than relying solely on first-occurrence ordering. Check every changed comparison and the complete newly graded option column, and repeat the endpoint audit with those reconstructed inputs.

I would additionally inspect the four decisive comparisons using the eager implementation already present, recording signed score differences and tie outcomes. The existing twelve-example anchor is reassuring for gross implementation errors, but correlations near one do not validate near-zero comparisons. Indeed, eleven of twelve sampled float16 eager scores differ numerically from the production calculation.

Disagreement would not refute a theorem conditional on a particular table. It would materially weaken the interpretation that the observed four-flip phenomenon is stable under reasonable implementations.

## 3. Meaning and priority in the paper

I recommend three substantive changes beyond correctness checks.

### 1. Make margin robustness central; keep the full range proof supplementary

The strongest narrative is:

> Optimizing the probability of winning by one decision creates an unavoidable vulnerability. Optimizing a meaningful margin can preserve frequent victories under the same measurement perturbation.

The universal 30.40% ceiling, the contrasting 75.97% result, and the 52-to-26 transfer deserve main-text space. Give the exact range in one sentence and move the circular coupling and grouped-reserve proof to the appendix.

### 2. Present frozen transfer as a mixed result, not general robustness

The whole-question frozen rule loses its majority under **all three** new measurements. That is genuine counterevidence, notwithstanding the enormous increase relative to independent sampling.

Meaningful margins are even more revealing: the frozen question coin wins by at least 26 decisions only approximately 2.42% under float16 and 2.72% under bfloat16. These figures should accompany the strict-first probabilities.

The context experiment is particularly informative: B improves its unconditional mean against A while its frozen question win probability falls to 12.62%. This distinguishes deterioration of the coordination signal from deterioration in the model’s average performance.

Refitting demonstrates recoverability with renewed score access, not transfer. The unknown original scoring implementation also prevents attributing the four flips specifically to floating-point precision.

### 3. Protect the eight-page argument from accumulated extensions

Keep the complete-question comparison, score-blind controls, sharp reserve theorem, IFEval simultaneous-rival counterexample, compact transfer table, and limited-independence guarantee. Retain the distinction between deliberate score-aware coordination and ordinary evaluation procedures.

Move the exhaustive ranking construction, secondary form-budget experiments, replication refinements, detailed optimizer sweeps, and extensive auxiliary benchmark results out of the main text. Another positive multiple-choice example is less valuable than a clearly verified transfer result.

## Publication judgment

**Publication:** I would advocate conference publication on the technical contribution as presented, with the verification defect corrected and the measurement linkage made auditable. The finite-table qualification is essential, not a weakness to conceal.

**Oral presentation:** Strong potential. The contrast between preserving every question’s distribution, dramatically changing the winner, and destroying optimality through four changed comparisons is unusually accessible and technically substantive.

**Outstanding Paper consideration:** Not yet. The reserve construction and sharp empirical example are impressive, but I would want the decisive neural comparisons independently validated and the contribution distinguished more explicitly from established extremal-dependence and balanced-sampling methods. The evidence currently supports a remarkable conditional evaluation result, not a general account of instability in deployed benchmarks.