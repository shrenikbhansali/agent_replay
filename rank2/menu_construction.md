# Spend the last verdict on a new answer or a second opinion?

This is a proposed prospective study for a **fixed bank of already generated answers**. It needs a separate registration before inspecting outcomes on its test partition. Preserve the [SQuAD design](../prereg/rank2_span_design.md), [article split](../prereg/rank2_span_enrollment.md) and their original tests. If the requisite outcomes have already been inspected, use this as development only.

## Four verdicts with a shared decision

Take the original evidence passage E. Group all ten answers by the exact-match normalization. Count votes by reader. Rank classes by descending votes, breaking ties by their best reader in the frozen historical order. Use that reader's actual answer as the representative. Call the first three classes \(A,B,C\). All systems' outputs and vote counts are available up front. No full-menu judge scores enter the policy.

Draw an ordered pair of different instruction judges \(j,k\) uniformly from the six possibilities. For deployment take one draw. For evaluation integrate the six **payoffs** exactly on each item.

1. Spend two verdicts from \(j\) on \(A,B\). Call the winner \(W\), the loser \(L\), and the absolute logit-score difference \(m\).
2. Spend two verdicts from \(k\). **Review** compares \(W,L\). **Admit** compares \(W,C\). Return \(k\)'s winner. All exact ties use the historical priority. With two classes use \(k\) alone on both, and with one release it directly, identically across policies.
3. Freeze the following prediction. Review when \(m\) is at or below judge \(j\)'s median on the unrestricted historical items having at least three classes. Admit otherwise. Use equal weights on represented historical articles, uniform eligible items within each, and the lower weighted median. Close calls may leave a credible runner-up. A decisive first comparison may eliminate that answer, leaving a better use for the second opinion. A confident first judge can also be wrong. The rule must earn its advantage on held-out articles.

This construction avoids cross-model comparisons of logit scales. Both branches expend two calls per model on the same passage, share the first three inputs and differ only on the last answer. The second judge receives independent pointwise requests, without the first judge's verdict. Charge logical model–answer evaluations before caching. Also report distinct token inputs, truncated lengths, prefill token totals by model and the two sequential stages. Longer answers and sequential dependencies can change real cost. Generation, passage acquisition and voting are common sunk inputs. This cannot establish a saving in the number of generators.

## A test that can reject the mechanism

Let \(g=1\) denote admission, \(R,N\) the review and admission outputs and \(\Delta=Y_N-Y_R\). Recover both potential outputs from the cached scores only **after fixing the rule**. The deployed action observes just its chosen fourth verdict. The gain over always reviewing is \(\mathbb E[g\Delta]\). The gain over always admitting is \(-\mathbb E[(1-g)\Delta]\). Only different normalized outputs can contribute. This gives a two-grade audit on precisely those disagreements, as in [the linked comparison result](mechanism_theory.md).

A harder comparator may choose a different fixed branch for each ordered judge pair \(h=(j,k)\). The gate's exact advantage over the best such comparator is
\[
\sum_h p_h\min\{\mathbb E[g\Delta\mid h],-\mathbb E[(1-g)\Delta\mid h]\}.
\]
This follows by separately choosing the better constant action in each cell. It rules out a gain explained solely by which judge serves first. Strengthen the field further by allowing each pair to keep \(W\) without consulting \(k\), giving \(3^6=729\) fixed policies. Separately require a win over the four branch assignments that can use whether \(W=A\), and over the four that can use whether \(A\) has a strict majority. These controls test simpler explanations for the margin cue.

Report the common first winner's accuracy, second-stage repairs and damage separately by gate branch. Repeat with Q and the preregistered disrupted passage, recomputing the historical median in each condition to accommodate different score scales. These are mechanism checks. A gain of the gate under E alone does not show that passage information caused the gain.

## Before opening assessment grades, bound how much is possible

For a fixed gate and fixed rival policies \(b\), let \(P_i\) and \(P_{ib}\) be their distributions over normalized outputs on item \(i\), integrating judge draws. Let \(w_i\) be the target weights. Using scores alone compute
\[
U=\min_{\lambda\in\Delta_{\rm rivals}}
 \sum_i w_i\,{\rm TV}\!\left(P_i,\sum_b\lambda_b P_{ib}\right).
\]
This is a **sharp ceiling on advantage over the best rival** for arbitrary grade means in \([0,1]\). Indeed the largest possible advantage is the maximum over those grade tables of the minimum payoff difference over rival mixtures. Finite-dimensional bilinear minimax interchanges the two. For fixed mixture, give grade one to positive residual coordinates and zero to the others. The positive mass is total variation. A single mixture applies to every item, while repeated choices of the same answer share one grade. This last restriction can sharply reduce a bound obtained by counting disagreements separately for each judge. For a realized binary exact-match table this remains an upper bound. Sharpness need not hold under deterministic reference restrictions.

The 729-policy family needs only six three-way distributions in this minimization. Every mixture induces one marginal per ordered pair, and independently drawing the six choices realizes those marginals. Additional standalone rivals can share the remaining mixture weight. A proposed rival mixture and its weighted total variation already certify an upper bound. Fit this witness using scores alone. If its value is below half a percentage point, a gain of that size on this finite panel is impossible. A larger ceiling supplies no positive evidence. Report the registered comparisons regardless.

## What would count as success

Use article-equal exact match on the registered full-containment population, then uniform questions within article. Include the cases with fewer than three classes. Also report the unrestricted population and the disagreement subset, with denominator, separately. In addition to the above rivals include normalized plurality, the historical leader, and one uniform judge taking its best of up to four representatives by vote order or historical order. On items with at least four classes these latter policies have the same expected verdict count **per model** under uniform randomization. Also show the best individual four-call judge and the original top-four readers. Separate the cheaper or differently distributed workloads.

Distinguish an allocation effect against the branch family from an operational win against all baselines. For each claim require every fixed paired contrast to pass a one-sided 5% test. Take the minimum of the individual lower limits. This intersection–union rule controls the composite null whenever the component tests are valid. Do not bootstrap an assessment-selected winner as if fixed. Use paired linked-article means, a one-sided Student interval across articles and leave-one-article-out sensitivity. The interval is approximate with few independent articles. Judges, normalized answer classes and questions in a shared article are not independent replicates. Show whether the minimum lower limit also exceeds the proposed half-point reporting threshold. Failure against a cheap selector leaves the operational claim unsupported even if the acquisition decision itself transfers.
