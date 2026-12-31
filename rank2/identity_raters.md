# Does the judge actually prefer to replace the incumbent?

Exploratory diagnostic after viewing the published assessment and controls. The [primary estimand](../prereg/rank2_identity_v1.md) remains intact. The biggest threat to interpreting it as a failure of judge preferences is the frequency of exact top ties.

## What existing aggregates already show

H keeps the best historical system. P maximizes the selected raw judge and spreads mass uniformly over top ties. T uses that same judge and resolves top ties by the historical system order, as in the [registered sensitivity](../prereg/rank2_identity_controls.md). All figures use full menus and the registered weighting of languages, tasks and linked items.

| Assessment | Mean top size | Multiple maxima | P switches | H strictly below top | Switches while H is top, as fraction of P switches | H minus P, points | H minus T, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIST25 | 12.02 | 98.95% | 92.67% | 13.86% | 85.04% | +3.51 | −0.97 |
| WMT26 | 2.24 | 38.03% | 86.30% | 76.66% | 11.17% | −0.68 | +0.11 |

Compute the first two and fourth columns from `extra[panel].ties.{mean,any,strict_leave}` in [controls](evidence/identity_controls.json). Average ten OEG and fourteen XLSum languages separately, then give those two tasks equal weight. Average four WMT directions equally. The third column is Pair's change probability in [assessment](evidence/identity_assess.json), `summary[source].expected_counts[1][0]`. Subtract the forced probability from change then divide by change, after averaging. The last columns are the primary and HistoricalTies contrasts. These are probabilities under the actual menus and tie rule, with no random ordering inferred for unreported latent scores.

* In **eight of 24 MIST panels**, H maximizes the chosen judge on every assessment item. Across MIST, T gains 4.49 points over P [3.32, 5.66] and 0.97 over H [0.20, 1.93]. Since T can leave H only on the 13.86% forced subset, that latter gain amounts to about seven points per forced switch. T uses history among replacements as well. The offset O minus T is −0.70 [−1.76, 0.31]. Evidence that O improves on P is compatible with much simpler use of identity at ties.
* The two human sources together have H−P = +1.42 [−0.13, 2.85] in the leave-automatic-out analysis. H−T is −0.43 averaging those two sources. Against the best raw judge per panel the empirical human-only margin for H is −0.06, with a one-sided 5% lower limit of −1.76. Avoid framing the equal-source headline as general evidence that raw judges choose below H in human evaluation.
* H scores strictly higher than P on 26.61% of MIST decisions and lower on 14.84%. One rater scores the complete menu, so this comparison survives any strictly increasing within-rater recoding. In WMT the corresponding rates are 37.75% and 31.77%, yet the expected point difference favors P. P's gains on its wins average about 23.9 points, versus 18.3 on H's wins. Magnitudes matter, and WMT slots can have different raters. [Same-rater triples](evidence/identity_screens.json) give H−P = −0.70 and changing only their recorded grades to averaged grades shifts that estimate by about 0.03 point. These triples have a different width and exposure distribution from the complete menu.
* Joint historical and assessment reweighting in [the refit check](evidence/identity_refit.json) still gives MIST H−P a positive mean of 2.79 and an empirical central 95% interval [0.67, 4.83]. This leaves the choice of tie rule as a distinct issue.

## A falsifiable separation

Define E to keep H whenever H is a maximizer and otherwise use P unchanged. It needs one incumbent identity and the judge's reported maximizers. The exact decompositions in [identity_raters.py](identity_raters.py) are

\[
 H-P=(E-P)+(H-E), \qquad T-P=(E-P)+(T-E).
\]

Here differences denote expected points. E−P is the contribution of random departures when H is already tied at the top. H−E isolates cases with a strictly preferred replacement set. T−E uses history only to distinguish those replacements. The MIST estimate `E-P_at_seven` is the contribution to E−P from items with judge maximum seven, including zeros elsewhere. A ceiling tie alone cannot establish hidden ranking or censoring.

If H−E remains positive, strict departures contribute to harm. If H−E is zero or negative while H−P is positive, random switching on ties accounts for at least the net loss. Also compare O−E and O−T. For each of P, E and T recompute targeting against that rule's own shares on each shared bootstrap draw. The difference `target_P-E` measures the targeting contribution from departures on H ties. Report signed win balances `net_H_win_*` as probabilities of H winning minus losing against each rule. All comparisons are exploratory and conditional on existing historical fits, menus and raters.

## Sharply bounded rating-scale sensitivity

Only assessment grades change. Within a panel keep the original split, decision, item weights and the actual individual ratings, including all repeats. For a payoff contrast write action difference $d_{is}$ and let $m_{is}$ be the number of ratings for that slot. For targeting take $d_{is}=p_{is}-q_s$ with empirical shares $q_s$. Each annotation enters with coefficient $c=100w_i d_{is}/m_{is}$ on normalized grade $y$. The code verifies the slot averages against the primary reader.

* A pure additive rater shift of at most $b$ points, without clipping, can move the contrast by at most $b\sum_r|\sum_{j\in r} c_j|/100$. The coefficient of $b$ is `additive_slope`. This bound is attained by choosing each shift's sign. It is exactly zero on same-rater MIST menus because every row contrast sums to zero.
* Allow nondecreasing maps $f$ of the human grade range into itself with $f(0)=0$, $f(1)=1$ and $|f(y)-y|\leq\epsilon$. Use one map per panel or independently per panel and recorded rater. The output reports separate sharp bounds for every contrast at radii 0, .05, .10, 1/6 and 1. Radius 1/6 is one MIST rating step. The final radius permits arbitrary spacing of ordinal thresholds. Multiple raters can have distinct category spacing even if additive shifts cancel.
* For sorted distinct grades including both endpoints, express $f(y)$ as the integral of $1[f(y)\ge v]$ over $v$ from zero to one. At each height, feasible first included indices range from the first upper bound reaching $v$ through the first lower bound reaching $v$. The objective is the corresponding suffix sum of coefficients. Both interval endpoints move to the right as $v$ rises. The leftmost minimizer can only move to the right, because newly added alternatives lie to the right and removed alternatives lie to the left. The same holds for maxima. Thus the integral of pointwise extrema is attainable. Piecewise linear interpolation between observed grades preserves all constraints.
* Bounds sum with the original positive panel weights because every panel can use a separate map. They are empirical sensitivity ranges, individually sharp for each contrast. Their endpoints need not occur under the same recoding across contrasts. Broad intervals under independent maps in sparse rater groups do not establish real bias. No exercise here covers fresh raters, historical refitting on recoded labels, omitted systems or latent grades.

## Reproduction

~~~bash
OPENBLAS_NUM_THREADS=1 python -B -m rank2.identity_raters --self-test
bash rank2/submit.sh id-raters 1 30 12G rank2/cpu.sh python -m rank2.identity_raters
~~~

The synthetic test checks the exact envelopes by exhaustive enumeration and exercises repeated scores, tie decompositions and paired draws. The real command requires all primary locks and verification, and writes aggregate `$RANK_PRIVATE/identity_raters.json` only. It checks relevant points and conditional intervals against existing outputs. The new human summary weights each WMT direction by 1/8, OEG language by 1/40 and XLSum language by 1/56. Fields measuring a maximum of seven apply only to MIST. No rater identifiers leave memory.
