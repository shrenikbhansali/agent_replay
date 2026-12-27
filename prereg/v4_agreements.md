# The old decisions invisible in a complete log of grades

27 December 2026. Secondary analysis after the original format contrasts and a graded-bank audit. The format, dual pilots and development four-way results are exploratory. Freeze the decomposition, baselines and predictions before testing on the new SQL pairs or shared-reader service transfers. This analysis does not change the [original allocation protocol](v4_crosswork.md) or the [parity protocol](v4_parity.md). It treats one deployed reader as fixed and makes no new checkpoint choices.

## Question

When everyone grades the two existing proposals the same way, the final grade cannot reveal which source the reader used. If a future replacement creates a disagreement there, how much of the change is unknowable from even a complete old grade log? Is the extra information in the choices themselves useful?

This question distinguishes **two passing training targets**, which provide the assignment intervention, from **two incumbent proposals with equal grades**, which include two failures. It is a hypothesis that selecting among two failures contributes to the effect. We do not train readers to pick a failure.

## Exact decomposition and identification

Let X, Y, Z be the incumbent, fixed partner and replacement grades. Let R be the binary old reader grade and C the indicator that this pure selector chose X. Primes denote new outputs, so C' refers to choosing Z. All are per request, service and position. There are four transitions, with pointwise contributions to the change in the reader's grade.

| Old agreement | New agreement | Contribution |
|---|---|---|
| Yes | Yes | Zero |
| No | Yes | Y − R. The old grade suffices |
| Yes | No | C' (Z − X). These questions include both old successes and both old failures |
| No | No | (C' − C)(X − Y). Only changes in the selected source contribute |

Consider the restricted class of selectors that keep the same source on each request under these replacements. The second row is known from grades. The last row vanishes. On the third row the answer depends on C, which every old binary grade leaves free. A complete record of all old grades includes performance on each item, each position and every slice of disagreements, but it omits chosen identities. Let B be the sum of Y − R on resolved disagreements, and N+ and N− be counts of newly created disagreements from two failures and two successes, respectively. The sharp bounds on retained gain are (B − N−)/n to (B + N+)/n. Assign the unresolved bits to the appropriate extreme to attain each endpoint. They bound the third row using C' even without stability. The fourth row then needs to be added. Compare the two services by half the difference of their gains, taking account of cuts with the prespecified sign. Use both formats on the same problems, but permit different source choices across formats. The bounds are information constraints for an unrestricted choice vector, not claims of attainability by a particular neural architecture.

Also bound retained gains when one knows the marginal number of old primary picks per service and position. On old disagreements R identifies C. Subtract these choices to obtain the number of primary picks among old agreements. Minimize or maximize by assigning exactly that many ones to the smallest or largest values of Z − X on those agreements. Repeat with separate old counts for 00 and 11. Report how often these increasingly informed sets straddle zero or exclude the realized sign. These are identification bounds under a model, not sampling intervals.

Logging the chosen identity on exactly the newly conflicting items suffices to predict the retained gain for this replacement. At logging time, the future replacement is unknown. To recover **all** hypothetical retained gains exactly, one bit on each old agreement is sufficient, and necessary in the worst case with arbitrary future grades. Two distinct choice vectors collapsed to one record would be distinguished by a replacement changing just one differing agreement. The conclusion is about lossless recovery of all such numerical contrasts. A sign prediction, approximation or a restricted family of changes could be much cheaper.

## Analyses fixed in advance

- For each two-proposal intervention, both slots and all available paired seeds, compute contributions on the full denominator for the four rows, splitting newly created disagreements by 00 and 11. Check that they reproduce the overall allocation and the difference between A and B. Report switching error separately on newly created and persistent disagreements.
- Primary predictions on transfer are opposite first-slot choices under A and B for the public BIRD plus APPS and public SQL format panels, in line with the parent protocols. We further predict that retention gets the sign right in both A and B for **each** reader in the primary BIRD plus APPS transfer, and that the old-grade-only identification interval includes zero in at least half the A/B first-position deployments on those three transfer comparisons. Test the predictions separately. Include both mirrored signs, the secondary SQL replication, joint SQL cut, arithmetic and neutral histories whether or not they support the prediction.
- Compare retained choice with the midpoint of the grade-only interval, the service-specific primary pick frequency inferred from old disagreements only, its frequency on old agreements only, frequency separately within 00 and 11, the original four-cell forecast and the simple overall pick-rate forecast. For agreement-only surrogates use the exact contribution of resolved disagreements and no contribution from persistent disagreements. Back off to half when a conditional subset is empty. Score absolute error, sign, and regret in traffic points per deployed checkpoint, then average. Give the version with all candidate and incumbent grades its appropriate cost. An improvement over the midpoint alone is insufficient to recommend logging extra information for a particular deployment.
- We will report any case where a grade-only bound is wide and an elementary outcome-based predictor still makes the right decision. Distinguish possibility of different outcomes from the empirical predictive value of logs. A high disagreement frequency does not establish sensitivity to the training intervention.
