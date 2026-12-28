# Same Expected Scores, Different Winners: How Dependence Changes Model Rankings

**Core claim:** Even preserving the complete distribution of comparisons for every question can leave enough freedom in cross-question dependence to turn an almost impossible leaderboard victory into an approximately 80% probability of finishing first.

## Updated assessment

The additions materially strengthen the paper. In particular, the question-level result is substantially more valuable than a correction to the abstract would have been, and the new attainment criterion is a genuine technical contribution beyond the original numerical certificates.

I retain my **conference acceptance recommendation**. I would now advocate an oral presentation more strongly. I would also take Outstanding Paper consideration seriously, although I distinguish that from recommending the distinction on the current evidence.

## Resolution of the original questions

| Original concern | Assessment |
|---|---|
| Preservation of complete question-level distributions | **Resolved substantively.** The new result addresses exactly the stronger restriction I requested. |
| Score-blind ordering conventions | **Resolved for both specified conventions.** Neither produces an upset. |
| Independent neural calibration verification | **Unresolved.** The proposed witness and inference provenance are pending. |
| Direct gap-based diagnostic | **Resolved mathematically; numerical verification incomplete.** The reported improvement is meaningful. |
| Excessive breadth and appendix organization | **Still unresolved editorially.** The proposed cuts are appropriate, but the paper needs to implement them. |

The strongest improvement is the comparison between the two opposite prompt-level restrictions:

- Arbitrary coordination **within** prompts, independence **between** prompts: at most 0.03157%.
- Independence **within** each prompt, arbitrary coordination **between** prompts: an attained 80.4014%.

This isolates where the consequential dependence resides. It is much more informative than simply exhibiting another successful adversarial construction.

The target-only question-level coin also matters: its reported interval of approximately \(0.51625597234\)–\(0.51625597248\) establishes a majority without using rival scores to construct the draws. This is a narrower success than the original 65%, but under a substantially stronger preservation requirement.

## Technical challenge to the new theorem

### The reserve-row argument appears sound

I tried to break the construction at three points: preservation of the original conditional distributions, integrality of the residual adjustment, and survival of previously released rival constraints. I did not find a counterexample satisfying the stated hypotheses.

The central identity deserves an explicit place in the proof. Write \(M\) for the conditional mean gap against A on the nonreserved rows, and \(b_i\) for the lower value of each reserved binary gap. Following rounding, the realized nonreserved gap is \(M+D\). Then

\[
\sum_{i\in R}q'_i
=\sum_{i\in R}q_i-D
=k-(M+D)-\sum_{i\in R}b_i.
\]

The right-hand side is an integer. Moreover, \(C\ge W\ge |D|\) ensures that every adjusted probability belongs to \([0,1]\). Since the rounding procedure preserves the starting marginals in expectation, \(\mathbb E D=0\), and hence \(\mathbb E q'_i=q_i\).

This works even when \(D\) itself is nonintegral, a potentially troublesome case. Restoring the original conditional distribution over **full options** given the selected binary gap then preserves the required option marginals, not merely their gap distributions.

The ordered release argument also survives scrutiny. There are at most \(r\) unsettled rows at the vertex retaining \(r\) gap equalities. Subsequent support restriction prevents earlier guarantees from being undone. Charging the reserved rows their worst possible contributions is conservative but valid.

This is a particularly attractive application of balanced randomized rounding. The general ingredients resemble the cube-method literature already cited, but the combination of ordered constraint release and a binary reserve absorbing the final discrepancy appears distinctive to me. I cannot establish priority from the supplied material alone.

### One qualification to the theorem statement

Explicitly require that \(p\) is a **certified upper bound**, not merely that the top-\(p\) conditional mean equals \(k\).

For example, a single row taking gaps 1 and 0 with probabilities \(3/4\) and \(1/4\) has top-half conditional mean 1. That entire high branch wins, but \(1/2\) is not the optimum: \(3/4\) is attainable.

This does not refute the submitted GPQA argument, which independently establishes the necessary upper bound. It illustrates why the generic theorem should distinguish attainment of a candidate probability from optimality.

### Arithmetic and certificate checks

The new prompt-level upper bound is internally consistent:

\[
\frac{6,625,399/37,800}{1-(-217)}
=\frac{6,625,399}{8,240,400}.
\]

The reserve capacity exceeds the required width by

\[
\frac{41,107,928-6(6,625,399)}{6,625,399}
=\frac{1,355,534}{6,625,399}>0.
\]

Using the independently reported mean gap, the implied conditional mean loss is

\[
\frac{p+424409/7560}{1-p}
=\frac{469231209}{1615001}
\approx290.55
\]

decisions, consistent with the verification record and the necessary minimum loss of 217.

**An especially important result is currently buried in the records:** the prompt-level certificate at \(k=52\) gives

\[
\frac{43,178,563}{70,308,000}\approx61.41\%.
\]

Thus even requiring a lead of at least two percentage points over every rival permits a majority victory under the stronger question-level restriction. This addresses the objection that the striking optimum is entirely a one-decision leaderboard artifact. I would promote this result to the main text, explicitly noting that its certificate uses prioritized cutoff ties and is not the target-only coin.

## Implementation audit

The alternative public-data verifier is persuasive on static inspection. In particular, `audit_question.py` explicitly enumerates the product assignments, checks their multiplicities, independently constructs the high-branch distributions, and verifies the capacity and rival inequalities using rational arithmetic. The two score-blind results exhaust 15,120 quantile intervals rather than relying on Monte Carlo sampling.

I did identify a concrete implementation vulnerability in the more general `tight.py` implementation. `compute` subtracts score arrays before enforcing a signed dtype. With a single unsigned eight-bit row `[[0, 1]]` and target column zero, the true gap is \(-1\), but unsigned subtraction produces 255. The resulting single-rival upper calculation can return one, followed by the `p == 1` path certifying a certain win. The dtype assertion in `summarize` is never reached.

This is a real counterexample to the unrestricted software interface, **not evidence against the supplied GPQA result**: `public_gpqa.rebuild` explicitly constructs signed 64-bit tables. Normalize or reject input dtypes before any subtraction, including in the other public entry points.

Additional verification limits:

- I could not execute either reconstruction or inspect the original PPE archive. The reported minima, support widths and capacities therefore remain conditional on the supplied records.
- `public_gpqa.py` imports `second_probability`, which is not included in this discussion excerpt. The two different JSON objects are also both headed `product.json`; distinguish certificate inputs from expected outputs.
- The six-draw result, the 219-model accounting and the new simultaneous diagnostic lack equivalent complete verification records here. I would not give those claims the same evidentiary weight as the prompt-level optimum.

These are manageable issues, not reasons to withdraw acceptance.

## Practical interpretation and auditability

The score-blind controls strengthen the negative conclusion: substantial shared randomness need not cause instability. The measured minimum leads of 31 and 12 decisions are particularly useful because they cover every realization of the two conventions.

The limited-access experiment is promising but requires precise interpretation. Its probability averages over newly sampled banks and a selected form. Preservation of the bank's average scores is not preservation of the full reference option distribution conditional on a particular realized bank. Moreover, in scalar PPE, access to reusable per-response scores may make assignment-level query budgets a poor representation of actual information cost.

The gap diagnostic directly answers my earlier question. Five scalar panels with twelve contrasts and five joint panels with five contrasts give \(60+25=85\) comparisons. A union bound over their paired lower tails requires no independence between panels. The reported four-unit and 0.1-pp floors are useful, although the latter is more interpretable across different credit scales. The 5.91% bound does not establish that the five-unit floor actually fails.

Retain the distinction between a predeclared distributional guarantee, an observed-file check, and evidence of independence. They are three different claims.

## What additional evidence would change my assessment?

### 1. Highest value: an independently specified transfer experiment

The strongest remaining alternative explanation is that favorable coordination exploits idiosyncrasies of the exact grading table available during construction.

Freeze the designated model, rule, information budget and option weighting using one scoring implementation. Evaluate the resulting unchanged distribution with independently obtained grades, ideally under a defensible variation of the evaluation protocol. Report both the original and transferred probabilities, including meaningful margins.

The existing decline to 0.30% under a changed judging instruction (§5, lines 293–302) already supplies important counterevidence to broad transferability. A successful independent transfer would substantially strengthen the practical case; repeated failures would support a narrower but still publishable interpretation.

### 2. Highest value for technical confidence: exhaustive small-instance validation

Compare the reserve criterion against exact full-file optimization on small heterogeneous tables, including nonuniform probabilities, fractional cutoff ties, competing binding rivals, and capacities exactly at the threshold. Include deliberately corrupted certificates and unsigned-input regression tests.

A false positive would be consequential. Failure to certify some attainable extrema would not be: the criterion is explicitly sufficient.

### 3. Multiple-choice experiments: useful, not necessary

A prospective answer-permutation experiment would improve the paper if it tests a genuinely different evaluation design without selecting the task after inspecting favorable ranges. The binary-grade uplift result supplies a principled prediction: order sensitivity shared identically by target and rival need not yield any advantage.

A valuable negative result would be a task with substantial individual order sensitivity but negligible differential advantage, or a roster for which the certified maximum remains below one half.

Additional successful examples alone would not materially change my publication recommendation. Evidence about **when the effect disappears**, and whether a frozen policy transfers, would matter more.

## What to keep in eight pages

| Main-text component | Approximate allocation |
|---|---:|
| Opening example, Figure 1, motivation and threat model | 1 page |
| Formal setup, PPE construction and precise experimental units | 1 page |
| Independent, score-blind, within-prompt and cross-prompt comparisons | 1.25 pages |
| Sharp upper bound, equality consequences and reserve theorem | 2 pages |
| Empirical scope, meaningful margins and negative controls | 1 page |
| Limited-independence guarantee and paired-gap diagnostic | 1 page |
| Related work, conclusion and essential qualifications | 0.75 page |

Keep the IFEval simultaneous-rival counterexample. It explains why the problem is not just a standard single-sum tail calculation. Retain the original explicit schedules as an independent supplementary attainment proof.

Move deterministic arbitrary-order constructions, replication refinements, adaptive renewal, second-pass design, extensive probability sweeps and hypothetical benchmark reductions out of the main narrative. Remove the unresolved neural calibration extension if its verification remains incomplete; it is not needed to establish the central result.

## Recommendation

- **Publication:** Conference acceptance. The stronger question-level result and finite attainment theorem reinforce an already convincing contribution.
- **Oral advocacy:** Strong. The contrast between the two prompt-level restrictions, followed by the reserve construction and the necessary cost of optimality, makes an exceptionally clear presentation.
- **Outstanding Paper consideration:** Credible candidate, but not yet an unqualified recommendation. The strongest case rests on the reusable attainment theorem, independently checkable sharp finite extrema, and unusually informative negative controls—not on accumulating additional benchmark examples.

I retain the previous scores: **soundness 4.5, excitement 4.5, overall 4, confidence 4, reproducibility 4**.

The principal remaining task is to make the strongest result the clearest result. The paper now has a compelling answer to a precise evaluation-design question without needing to suggest that ordinary benchmark randomization routinely produces such reversals.