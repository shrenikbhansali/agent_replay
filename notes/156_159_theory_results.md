# Recovering a response to evidence despite a constant choice

15 December 22:56 UTC. [Proofs](../paper/continual/shiftproof.tex) and [analysis](../src/cl_shift.py), [evaluation](../src/cl_shift_report.py). 7777388 verified all 13,824 1B request-by-history instances from 155. 7776970 failed a preliminary counterexample, 7776986 checked 720 linear programs and 7776990 ran the one-split pilot. No extra GPU runs. [Plans](156_margin_pre.md), [identification](157_offset_pre.md), [design](158_design_pre.md), [longer codes](158_longer_pre.md) and [relevance](159_gate_pre.md). The relevant PACT paper is [Yida Lin](https://arxiv.org/abs/2609.35865). The unrelated quantum physics paper in read_cl29 was a wrong identifier. The corrected task vector paper is in read_cl30. The PACT PDF, arXiv ID and digest are in read_cl32. Prior work motivates the use of paired logits. We do not claim to have invented calibration, cyclic consistency or Hamming codes.

## Sharp finite comparison

Fix one request and four keys. A single additive shift of the three scores must make the policy select the value at the true key for *all* 81 possible assignments with strictly positive margin. The shift can differ across requests. It cannot depend on the actual assignment. An exact criterion uses the minimum cycle mean of pairwise worst-case score differences. The oracle certificate uses the true key. It does not propose or learn a shift for use at deployment. Strict feasibility for some key can be tested without labels by checking each candidate separately.

Three score observations from a table whose four columns have identical histograms and are all distinct identify every key with a strict shift certificate by summed logits. The measured implication holds on all 570/570 CLINC and 523/523 BANKING Unrelated cases meeting the condition. Even on those ruled out the three-read correlation still gives 44.4/54.3% key accuracy. The theorem is sufficient. Earlier score centering in 144 concerns a different, additive model. Three calls are necessary to identify the key for four keys and three actions even with adaptive deterministic choice, and attain the optimal noise radius at that budget. These statements concern unconstrained score maps and the stated shift assumption. See the separate statement about identifying only the currently requested action.

For a fixed query budget the worst-pair squared separation in the paper's units is zero up to two queries and floor(5q/6) thereafter, except 9/2 at q=6. An early search (7777027) wrongly forced all three symbols on every row. The revised 7777031 tried to realize the Hamming upper bound at six, which is impossible. 7777048 verified all 7,776 canonical six-row tables capable of exceeding four, by rational arithmetic. Ninety-six attain 9/2. 7777067 found distinct longer rows at 11, 12, 18. CPU 7777073 checked 58 tables, 243 adaptive continuations, 3,578 arc sets and 1,856 cycles. [Exact enumeration](../src/cl_query_special.py), [design checks](../src/cl_offsetcode.py). These do not assert adaptive optimality for general budgets. The available nine-call empirical table was fixed earlier and has minimum distance six. The optimized table has distance seven. Do not retrospectively identify the two.

## Empirical certificate

[Full counts](../results/cl/shift_olmo1/support.csv). Percent of Unrelated requests which always returned the correct ordinary default under all applicable assignments. First entry pools the three training replicates, parenthesis gives the unweighted mean over replicates.

| Test | CLINC, 307 cases | BANKING, 380 cases |
|---|---:|---:|
| Some fixed shift succeeds |49.2 (49.1)|44.7 (45.4)|
| Margin at least 0.25 |36.5 (36.6)|27.6 (28.7)|
| Three-probe average subtraction |40.1 (40.0)|30.3 (29.9)|
| Nine-probe average subtraction |42.3 (42.0)|34.5 (35.1)|
| Full-grid average subtraction |42.0|34.7|
| Subtract blank logits |6.2|5.3|
| Three-probe raw score correlation identifies key |72.0 (71.9)|76.1 (75.7)|

These results meet both 156 thresholds. Across *all* requests of this history, direct F81 is 35.4/27.3. The common shift test succeeds on 74.2/68.1, an increase of 38.8/40.8 points in feasible requests. Nine-probe mean subtraction on all inputs reaches 70.7/60.3 F81 and 0.0/0.0 U81 on unrelated lists. This last failure is decisive. Applying the same 144 relevance gate yields 60.5/52.9 J244 vs 34.0/26.6 direct with the explicit review rule. Gated selection of the key by nine correlations scores 63.5/66.8. [Accuracy](../results/cl/shift_olmo1/rates_means.csv).

## A test of relevance fails

The rule in 159 fires on an irrelevant list if *some* key admits a shift on the probe rows. On three calls the false triggers are 84.4/81.5%, on nine 33.6/22.3%, on all 81 cases 16.4/10.9%. The nine-query rule gives 59.9/61.8 J5 and 52.0/56.0 J244. The matched calibrated correlation gives 65.8/68.8 and 63.5/66.8. All four deficits exceed five. The prediction of close agreement therefore fails. A policy over a list may have a stable dependence on one of its fields even when none should apply. Keep the negative calibration and the unrelated condition explicit. [Trigger rates](../results/cl/shift_olmo1/trigger_means.csv).
