# Can the historical winner and the routing judge both be overoptimistic?

This is an **exploratory analysis after seeing the primary results**. I used the aggregate scores, means, shares and forecasts in the three historical locks and [identity_assess.json](evidence/identity_assess.json). All proposed forecasts are computed using historical quantities and unlabeled assessment actions only. Their design, selection and evaluation here use the same benchmark. They require new validation.

My preferred main result combines the exact forecast-error decomposition below with the observable two-bin test of switching margins. The first says how much of the failure involved choosing a noisy historical winner. The second finds strong overprediction even after retaining only apparently lucrative switches. A new label-free diagnostic for future routing compares how much within-system *score* variation the winner exploits on history and on the ungraded assessment prompts.

## 1. An observable distinction between two errors

Use \(x_s\) for historical mean grade of system \(s\), \(\mu_s\) for assessment mean, \(H\) for the fixed historical ordering, \(P\) for the selected raw judge and \(O\) for its fixed-effects correction. At width \(k\) write \(p_{is}\) for a rule's selection probability and \(q_s=E_i p_{is}\) for its shares. Let \(S=V-q^\top\mu\) be its targeting term. At full width \(q_H=e_h\), with \(h=\arg\max_s x_s\) after deterministic tie breaking. All units below are points on the 100-point scale unless otherwise indicated.

For any frozen rule \(R\), let \(c_R=q_H-q_R\). Both the real advantage of History and its locked Shares forecast have the exact forms
\[
 H-R=c_R^\top\mu-S_R,\qquad
 \widehat{H-R}=c_R^\top x-S_R^{\rm old}.
\]
The old signal uses the policy fitted on the entire history on that same history. Consequently
\[
 \widehat{H-R}-(H-R)
 =c_R^\top(x-\mu) -(S_R^{\rm old}-S_R).
\]
This permits recovering the historical signal from the public forecasts and aggregate shares. The two right-hand terms are separately measurable. Standardizing each panel's scale before averaging gives the following discrepancies for Pair.

| Group | Forecast mix cost | Realized mix cost | Forecast targeting | Realized targeting |
|---|---:|---:|---:|---:|
| Main | 9.943 | 7.656 | 3.176 | 3.038 |
| WMT26 | 4.87 | 2.55 | 3.34 | 3.23 |
| OEG | 7.56 | 5.39 | 1.25 | 1.08 |
| XLSum | 9.58 | 3.87 | 0.52 | 1.14 |
| RouterBench tasks | 16.39 | 15.79 | 5.30 | 4.77 |

Thus the mean 2.149-point overprediction of History's advantage over Pair is 2.288 excess mix cost less 0.138 excess targeting. For PairOffset, the corresponding discrepancies are 0.095 and 0.321. The full-width offset shares load on some of the same high historical means as \(H\), so errors in their difference can cancel. The large XLSum mix discrepancy and the small discrepancy on the much longer RouterBench histories support a measurement-error hypothesis. Direction-specific drift, dependence across prompts and changes in grade distributions remain alternatives. This decomposition identifies realized terms while leaving the cause open. Small mean errors may also conceal opposite panel errors.

### A falsifiable version of the historical selection effect

Suppose \(x=\mu^*+e\), where \(e\) is mean-zero error relative to stable population means \(\mu^*\). Selecting the best available \(x\) makes the selected error nonnegative in expectation. Indeed the best available true system has zero expected error, its \(x\) is no larger than the selected \(x\), and its true grade is no smaller. The same argument applies conditional on every menu. For a fixed raw judge independent of \(e\), \(E[q_P^\top e]=0\). A judge selected using the historical labels need not satisfy that independence. A correction using those labels generally does not.

A more informative local formula is available in a Gaussian working model. For a score vector \(W\) on a fixed menu \(A\), let
\[
 b_{st}=f_{W_s-W_t}(0)
 \Pr(W_u<W_s\ \forall u\in A\setminus\{s,t\}\mid W_s=W_t).
\]
With nonsingular Gaussian score contrasts and jointly Gaussian errors \(e\) of mean zero,
\[
 E[e_{\arg\max W}]=
 \sum_{\{s,t\}\subset A} b_{st}\operatorname{Cov}(e_s-e_t,W_s-W_t).
\]
To prove it, differentiate the probability that \(s\) wins with respect to the mean of \(W_t\) for \(t\ne s\). Only the moving pair boundary contributes, giving \(-b_{st}\). Translation invariance gives the diagonal derivative \(\sum_{t\ne s}b_{st}\). Gaussian integration by parts against the winner indicators, or differentiation of their Gaussian density, gives the covariance times this Jacobian. Summing the two orientations proves the formula. Averaging over random menus preserves it. This is a specialization of the selection-optimism and discontinuous Stein literature, including [Smith and Winkler](https://scholars.duke.edu/publication/798952) and [Tibshirani](https://arxiv.org/pdf/1402.1920).

For \(W=x\) and iid historical errors of variance \(\tau^2\), the optimism is \(\tau^2\) times the right density of the top-two score gap at zero. Each near tie contributes its two orientations. For \(O\), use the covariance with its *corrected* scores, which can differ substantially. This predicts most optimism when history is short **and** competitors crowd together at the winning boundary. Large stable gaps can make it tiny even in a large roster. A single observed full-width top gap cannot estimate a density reliably. Ties, integer ratings and variable-size groups make the Gaussian approximation particularly fragile in MIST. Independent historical resplits are a more credible test of this mechanism.

### Why a homogeneous winner model is inadequate

If generator pairs of grade and policy score \((Y_s,W_s)\) are iid jointly Gaussian, then the expected selected grade is
\[
 E Y+\frac{\operatorname{Cov}(Y,W)}{\operatorname{sd}(W)}
       E\max_{1\le s\le k}N_s
\]
for iid standard normals \(N_s\). Condition on all scores and apply the affine conditional mean. A bounded-grade analogue with a common standardized score law and an affine conditional mean has the same shared shape. It allows some policies to beat others but forbids expected sign changes across widths. It also predicts how strongly every pair gap should amplify.

Using each panel's **observed assessment width-two contrast** as input and applying the Gaussian multiplier panel by panel predicts a main full-width \(H-P\) of 2.752, versus 4.618 observed. It predicts \(O-H=+1.957\), versus \(-0.409\). On RouterBench it predicts \(O-H=+3.768\), versus \(-2.658\). Five panels reverse signs for \(H-P\), eight for \(O-H\). This descriptive check is deliberately generous to the model. It is neither a pre-outcome forecast nor a formal hypothesis test. Shared prompts, a fixed heterogeneous roster and binary or ordinal grades make iid Gaussian systems implausible as an exact model.

## 2. An exploratory forecast using only the locks and future shares

The prediction issue involves the means of the **selected identities** and the price paid for switching away from them. Shrinking the historical winner alone can change the sign for the wrong reason. Shrink the entire system profile before applying the contrast \(c_R\), leaving the observed historical action, judge and future shares unchanged.

Let \(C\) be the exact name intersection across languages of a task and \(d=|C|\). For each language \(\ell\), compute \(z\), the mean of the other languages' historical profiles after centering each on \(C\). Let \(x^\circ\) be the current historical profile centered on \(C\). Use grades in \([0,1]\) here. Define
\[
 u=\frac{\operatorname{mean}_{s\ {\rm in\ own\ roster}} x_s(1-x_s)}
          {\#\text{ historical groups}},\qquad
 \lambda=\left[1-\frac{(d-3)u}{\|x^\circ-z\|_2^2}\right]_+,\qquad
 \widetilde\mu_s=\bar x_C+\lambda x_s^\circ+(1-\lambda)z_s .
\]
Set \(\lambda=0\) when the denominator is zero. Hold the original means outside \(C\), and use the unmodified forecast when there are no same-task peers. The latter applies to both RouterBench tasks. The resulting number is a contrast predictor, so it is not clipped as a probability.

This is a positive-part James–Stein-style heuristic in \(d-1\) centered dimensions, following the idea in [Efron and Morris](https://www.medicine.mcgill.ca/epidemiology/hanley/bios602/MultilevelData/EfronMorrisJASA1975.pdf). The variance proxy plugs historical means into a Bernoulli dispersion divided by group count. It can considerably overstate variance for averaged ordinal grades. Shared documents, heterogeneous systems, group weights and choice of the maximum invalidate a direct James–Stein dominance claim. In particular translated historical prompts are dependent across some languages. The peer profile is withheld by language, with no independent-validation claim.

**Motivation.** In a Gaussian random-effects model with common centered profile \(z\), language deviations of variance \(v\) and independent measurement variance \(u\) on the centered subspace, the posterior mean is this blend with weight \(v/(v+u)\). This follows by completing the square. If the action shares supply no further information about mean errors and expected targeting is the old signal, the plug-in posterior mean is Bayes optimal for predicting the contrast under squared loss. With the correct full posterior, the same forecast also determines the optimal binary adoption decision by its sign. Replacing unknown variances with a dispersion proxy, estimating the target and borrowing across different directions are empirical choices, so the observed result must stand on validation.

Replace the locked Shares prediction by
\[
 \widehat{H-P}_{\rm pool}=\widehat{H-P}_{\rm shares}
                     +(e_h-q_P)^\top(\widetilde\mu-x),
\quad
 \widehat{O-P}_{\rm pool}=\widehat{O-P}_{\rm shares}
                     +(q_O-q_P)^\top(\widetilde\mu-x).
\]
All results below retain the original panel weights. Hits count panels equally. Regret chooses History over Pair at a strictly positive predicted advantage.

| \(H-P\) forecast | Bias | MAE | RMSE | Hits / 30 | Decision regret |
|---|---:|---:|---:|---:|---:|
| Locked CV | −0.202 | 3.382 | 4.244 | 20 | 0.784 |
| Locked Training | 1.738 | 2.914 | 3.971 | 26 | 0.421 |
| Locked Shares | 2.149 | 2.692 | 3.984 | 26 | 0.421 |
| Peer profile on the common systems | −0.331 | 1.710 | 2.088 | 26 | 0.192 |
| Half each | 0.909 | 1.885 | 2.426 | 27 | 0.153 |
| Nonnegative fitted peer slope | −0.028 | 1.713 | 2.124 | 26 | 0.169 |
| Positive-part pooling above | 0.141 | 1.483 | 1.936 | 29 | 0.009 |
| Rescale local deviations by capped peer-to-local squared norm ratio | 0.908 | 2.823 | 3.631 | 24 | 0.569 |

Always choosing History already gives 26 correct signs and regret 0.421. Pooling predicts all four WMT signs and 23 of 24 MIST signs. Its one miss is Japanese XLSum, where Pair gains 0.79. Four predicted margins are below half a point in absolute value. For \(O-P\), MAE drops from 2.632 to 2.073 with identical 24/30 hits. A separate extrapolation from history-only utility at widths 2 and 8 keeps the historical order fixed and evaluates it at the pooled means. It leaves the smaller-width raw judge training grades unchanged since those winner shares are absent from the report. Predicting the growth of \(H-P\) from 2 to full has MAE 1.497 versus 2.371 for unpooled Shares, with 24 versus 20 correct signs. From 8 to full the MAE is 1.050 versus 1.276. These growth comparisons change the prediction inputs at smaller widths, so they are secondary.

**A hard negative check.** For each raw judge separately we have its training utility and future shares but only the selected Pair judge's historical targeting. Apply the profile correction to Training, then evaluate on the 166 panel–judge combinations excluding the selected Pair judge. MAE improves from 3.453 to 2.664, but adoption regret rises from 0.178 to 0.238. Across all 196 raw combinations, choosing a judge by the resulting adjusted forecasts raises selection regret from 0.650 to 1.146. The evidence does not support using this rule for general judge selection. These are correlated outcomes, with different forecast inputs from the main Shares-based comparison.

**Recommended test.** Freeze the exact roster intersection, unchanged formula, task definition and fallback. Validate the forecast on a new historical/assessment split from genuinely new panels against Training, CV, Shares, the peer-only rule and a fixed half blend. Score the estimation error and the actual adoption regret separately. The striking 29/30 result came from several post-outcome variants and should not be sold as confirmatory.

## 3. Which part of the judge's signal reaches deployment?

### Exact within-system comparison theorem

Choose a scalar judge \(Z\) and any frozen positive-scale correction \(aZ_{is}+b_s\), \(a>0\). Raw Pair and its positive-slope offset both qualify. Write \(X^\perp_{is}=X_{is}-\bar X_{i\cdot}-\bar X_{\cdot s}+\bar X_{\cdot\cdot}\), using panel weights over items and uniform weights over systems. Put \(\langle C,D\rangle=E_i\sum_s C_{is}D_{is}\). Define
\[
 F_k=\langle p_k-q_k,Z^\perp\rangle,\qquad
 S_k=\langle p_k-q_k,Y^\perp\rangle .
\]
The second quantity is the grade targeting statistic. The first is its **score** analogue, measurable without any deployment grade.

Independently draw two prompts \(i,j\), use the same random menu and the same uniformly random system priority to refine score ties on both. Let the two winners be \(s,t\). Define the double difference
\(\Delta X=(X_{is}-X_{it})-(X_{js}-X_{jt})\).
Then
\[
 2F_k=E\,\Delta Z,\qquad 2S_k=E\,\Delta Y,\qquad
 \Delta Z>0\ \text{whenever }s\ne t .
\]
Indeed, expanding the four terms gives twice the own-item mean minus twice the shuffle baseline. The common menu and tie priority are independent of both prompts, preserving the marginals. The score preferences in opposite directions cancel the fixed offsets after addition. Both comparisons cannot be exact ties when the distinct winners use the same priority. Thus a winner change has strictly positive double score difference. In particular \(F_k=0\) implies \(S_k=0\). This also covers the constant-order case separately.

When \(F_k>0\), the slope that actually matters is
\[
 \beta^{\rm win}_k=\frac{S_k}{F_k}
     =\frac{E[\Delta Z\,(\Delta Y/\Delta Z)\,{\bf1}\{s\ne t\}]}
            {E[\Delta Z]} .
\]
The numerator uses zero on unchanged winners. By contrast the unconstrained two-way least-squares slope on that table is
\[
 \beta^{\rm fit}=\frac{\langle Z^\perp,Y^\perp\rangle}{\|Z^\perp\|^2}
 =\frac{E[\Delta Z\,\Delta Y]}{E[(\Delta Z)^2]},
\]
where the last expectations now use **two independent uniform systems**, independent of the two prompts. Expansion gives \(4\langle Z^\perp,Y^\perp\rangle/T\) in the numerator and the analogous denominator. This slope weights all pair comparisons by squared score difference. The winning slope weights only realized winner changes, by the first power of their double difference. The deployed implementation also clips the fitted slope at zero. Neither the pair agreement criterion nor the regression guarantees positive targeting at the required width.

The following example isolates the discrepancy. Use five equally weighted cyclic rotations of scores \((4,3,2,1,0)\). Rotate the grades in the same way, using either \(10010\) or \(01100\) in score order. Both tables have identical system means 0.4, fitted slope 0.1, uniform shares at every width, Pair and Offset rankings equal, and width-two value 0.5. Full-width utility is one in the first world and zero in the other. Even exactly correct mean profiles and slopes cannot decide the sign without a condition on the selected tail.

### A sharp projection check and a forecast

For \(D=p_k-q_k,\ X=Z^\perp,\ U=Y^\perp-\beta^{\rm fit}X\), one has \(\langle U,X\rangle=0\). By Cauchy–Schwarz,
\[
 |S_k-\beta^{\rm fit} F_k|
 \le \|U\| \sqrt{\|D\|^2-F_k^2/\|X\|^2}.
\]
Assume nonzero \(\|X\|\). This is sharp over real grades with fixed means, slope and residual norm by choosing \(U\) along either sign of the projection of \(D\) perpendicular to \(X\). If that projection vanishes, the gap is zero. Bounded grade constraints can tighten it. For strict rankings, \(\|D\|^2=\sum_r w_{kr}^2-\sum_s q_{ks}^2\), where \(w_{kr}=\binom{T-r}{k-1}/\binom Tk\). This follows by expanding the variance and using the same rowwise winner mass permutation. Uniform ties can only lower the first term by averaging. The square-root multiplier is measured on ungraded future scores and precisely describes the scope for grade residuals orthogonal to the fitted judge to matter. It can grow with width. A large multiplier signals exposure to misspecification, without predicting its sign.

A prospective forecast can transfer the historical winning slope in place of a constant targeting term with
\[
 \widehat{H-R}_k=c_{R,k}^\top\widetilde\mu -
       \beta^{\rm win,old}_{R,k} F^{\rm new}_{R,k}.
\]
It differs from the Shares forecast if the ungraded winner changes exploit more or less score variation than before. It only assumes stability of a scalar weighted mean of local slopes at the requested menu law. It can still fail under judge selection, prompt shift, recalibration, or saturation in extreme scores. A near-zero historical denominator makes it unstable. If old exposure is zero and new exposure positive there is no identified historical slope. Record that case before selecting any fallback. If future exposure vanishes the future targeting term is zero exactly.

For any candidate slope \(b\) and profile estimate \(m\), suppose \(|\beta^{\rm win,new}-b|\le r\) and \(\|\mu-m\|_\infty\le u\). Then the forecast error is at most \(rF_k+u\|c_{R,k}\|_1\) by the triangle inequality. The two sensitivity coefficients are known without grades. At full width the second is exactly twice the switch probability from \(H\). If an independent calibration source can justify the radii, this gives an actionable no-switch band. The aggregate evidence lacks the \(F_k\) values. This forecast is a proposed prospective test, without an empirical win claim.

## 4. Why a score adjustment helps on pairs and loses on the full menu

Write \(x_s\) for the anchor and \(d_{is}\) for the estimated increment. PairOffset uses \(x\) equal to historical grades and \(d=\widehat\beta(Z-\bar Z^{\rm old})\). Compare ranking by \(x\) with ranking by \(x+d\). For each prefix size \(r<T\), let \(A_r,B_r\) be the top \(r\) identities in the anchor and adjusted rankings. Average over prompts and the deployed tie rules. Define
\[
 C_r=E\left[\sum_{s\in A_r}x_s-\sum_{s\in B_r}x_s\right],
 \qquad
 D_r=E\left[\sum_{s\in B_r}d_{is}-\sum_{s\in A_r}d_{is}\right].
\]
Both are **unlabeled**. Prefix optimality of the two rankings gives \(0\le C_r\le D_r\). Let \(a_{kr}=w_{kr}-w_{k,r+1}\). Summation by parts gives \(C(k)=\sum_{r<T}a_{kr}C_r\) for the grade-anchor sacrifice and \(D(k)=\sum_{r<T}a_{kr}D_r\) for predicted increment. The terms at \(r=T\) vanish.

Suppose the decision-relevant grade expectation is \(x_s+\theta d_{is}+a_i\), with common reliability \(\theta\), and remaining errors have mean zero against the policy contrast at each width. Then
\[
 V_O(k)-V_H(k)=\theta D(k)-C(k).
\]
When \(D(k)>0\), the observable break-even reliability is \(b(k)=C(k)/D(k)\in[0,1]\). Low reliability alone need not hurt an adjustment that sacrifices very little historical quality. The same reliability can hurt on menus dominated by a costly incumbent.

**Width prediction.** If \(C_r/D_r\) is nonincreasing with rank index on positive denominators, \(b(k)\) is nondecreasing with width wherever defined. Thus as \(k\) increases the sign can go from positive to negative only once under a common \(\theta\). Indeed \(b(k)\) is a weighted mean of those prefix ratios with weights \(a_{kr}D_r\). For \(k\ge2\),
\[
 a_{kr}=\binom{T-r-1}{k-2}/\binom Tk,\qquad
 \frac{a_{k+1,r}}{a_{kr}}=
 \frac{k+1}{(k-1)(T-k)}(T-r-k+1)
\]
on the active support for \(k<T\). The likelihood ratio is decreasing in \(r\). Weighting an ordered sequence by these factors increases the mean, by nonnegative covariance of two equally ordered sequences. Zero denominators also have zero costs. The reverse order gives the reverse conclusion. Checking whether actual prefix ratios are ordered, whether the estimated break-even threshold crosses a historical reliability estimate, and whether the effective slope varies materially across widths makes this a falsifiable model. No such monotonicity follows from fitting least squares.

An exact assessment diagnostic is \(\theta_{\rm eff}(k)=(V_O-V_H+C(k))/D(k)\), where defined. It absorbs errors in the anchor as well as in the increment. When only the cost is released, a positive numerator and \(D(k)\ge C(k)>0\) imply the upper bound \(1+(V_O-V_H)/C(k)\). At full width, LiveCodeBench has \(C=6.286\) and \(V_O-V_H=-1.916\), so \(\theta_{\rm eff}\le0.696\). MMLU-Pro has \(C=3.569\) and \(V_O-V_H=-3.400\), giving \(\theta_{\rm eff}\le0.048\). These are realized aggregate inequalities. Future slopes remain uncertain. They directly reject exact realization of the model-predicted gains on these panels.

## 5. A winner's-curse check available now

The locked Rich rule scores each candidate in grade units. Bonus adds 10 points only to the full-width historical incumbent. At full width those two policies and History reveal the payoff of **two distinct margin bands** with no new sweep or fitting. A departure means selecting any system other than the incumbent. On a departure the predicted margin is the best alternative's Rich score minus the incumbent's Rich score.

Bonus retains departures at margins at least 10, with a fractional split for exact ties. It suppresses departures at margins between zero and 10, including tie mass at either endpoint. To prove nesting, couple the two policies with the same random priority on tied identities. Raising only the incumbent's score can either preserve the winner or replace a challenger by the incumbent. It can never switch from one challenger to another.

Let \(p_R,p_B\) denote full-menu departure probabilities and \(G_R,G_B\) the grade changes from History for Rich and Bonus. The actual gain per retained departure is \(G_B/p_B\). Per suppressed departure it is \((G_R-G_B)/(p_R-p_B)\). Both the mix and targeting components split by the same subtraction and normalization because they are linear in the policy probabilities. Divide weighted totals by weighted masses before interpreting these quantities as conditional means. The primary weights and tie rules remain fixed.

| Group | Suppressed mass | Gain per suppressed departure | Retained mass | Gain per retained departure |
|---|---:|---:|---:|---:|
| Main | .488 | −3.43 | .173 | +0.94 |
| WMT26 | .592 | −1.04 | .127 | +12.48 |
| OEG | .426 | −3.57 | .039 | +9.26 |
| XLSum | .566 | −7.01 | .102 | −7.50 |
| LiveCodeBench | .425 | −3.60 | .234 | 0.00 |
| MMLU-Pro | .326 | −5.52 | .406 | −4.43 |

The retained departures claim at least ten points and return 0.943 overall. Their mean **score minus realized advantage** is therefore at least 9.057 points. On suppressed departures the analogous lower bound is 3.435. At full width the observed mix sacrifice is actually higher per retained departure than per suppressed one, 4.667 versus 3.620. The targeting term per departure rises from 0.185 to 5.610. This mix of sources changes with the gate. It would be incorrect to infer every task improves its targeting. The negative XLSum and MMLU-Pro retained gains especially argue against universal calibration of the selected margin. All statements concern the grade-scale interpretation of this specific supervised score. They do not assert calibration should hold for an arbitrary raw reward scale.

This diagnostic is stronger than counting how often policies agree. It tests an actual implication of the score units and bounds selected-margin optimism without needing any score margin density or choosing a threshold from the answers. It still uses post-outcome analysis of a prespecified policy. I would report the two bands, obtain paired resampling intervals for the estimates if authorized, and avoid invoking a population-level violation from these point estimates alone.

### A decision interpretation of the bonus

Assume nominal conditional grade predictions \(m_{is}\) and a common additive error \(\delta_s\) for each identity with \(|\delta_s|\le u_s\), plus residuals orthogonal to the available policy contrasts. At full width the worst grade change of any given policy versus the fixed incumbent \(h\) is exactly
\[
 E\sum_{s\ne h}p_{is}(m_{is}-m_{ih}-u_s-u_h).
\]
The adverse signs are simultaneous for every policy because mass only leaves \(h\). Setting \(\delta_h=u_h\) and \(\delta_s=-u_s\) for the others attains the bound. The maximin rule ranks challengers by \(m_{is}-u_s\), retaining \(h\) unless a challenger beats \(m_{ih}+u_h\). Equal radii of five points imply the ten-point Bonus rule. This interpretation does not establish that five points is a valid radius. With changing availability the incumbent varies, so the formula is still a lower bound but can be conservative. If misspecification arises from the realized top-score noise rather than persistent identity errors, this guarantee need not apply.

A distinct practical follow-up would estimate the **gain conditional on the best alternative's score margin** on an out-of-fold historical calibration split, then integrate this function over future ungraded margins. Train judge selection, coefficients, historical winner and challenger scores within each training fold. Never treat the selected and scored training rows as independent validation. Pair the resulting forecast with a simple always-History comparator and a fixed positive bonus. The observed return on the two bands alone does not justify assuming monotonicity or tuning a new threshold on the same test data.

## Reproduction and scope

* Run [identity_theory.py](identity_theory.py) with Python 3 from the repository root. The script verifies the three locked baselines against the aggregate report. Use the JSON option for every panel-level summary and the width and transfer checks. It does not load the underlying archives.
* [identity_theory_switch.py](identity_theory_switch.py) is an array-only implementation. The only command-line action is a synthetic check by direct enumeration over menus and tie priorities. The importable functions accept arrays in the user's grade units. The path routine uses the actual historical priority if supplied. Match the deployed definition exactly around numerical ties before using it on archived panels.
* In a future run, pass one historical raw judge matrix, historical grades and weights, then its unlabeled future score matrix and weights to the transfer routine. This reports the constant-targeting and transported-slope forecasts, the observable projection multiplier and prefix thresholds. The new diagnostics have **not** been run against underlying records.

~~~bash
python3 -B -m rank2.identity_theory --json
OPENBLAS_NUM_THREADS=1 python3 -B -m rank2.identity_theory_switch
~~~

**Scientific judgment.** The decomposition and two-band diagnostic directly address the observed phenomenon. The historical pooling result is promising but selected after the fact. The exact switch comparison identity explains which score signal a user should check before relying on an offset. Its relationship to the all-pairs fixed-effects slope and the prefix break-even condition are useful explanatory tools. I have not established priority for these results. I would keep the Gaussian model as a testable failure case in the appendix.
