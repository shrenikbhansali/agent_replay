## My recommendation

**Write a paper about the decision value of knowing which generators compete together, beyond knowing how often every pair competes.**

Do not write a paper whose principal claim is that judge rankings can reverse. Do not make the menu-expansion result the centerpiece, despite its substantially larger effect size.

The most interesting scientific question here is:

> If two deployment environments have identical generator frequencies and identical pairwise encounter frequencies, how much can we lose by insisting on recommending the same judge for both?

You have an unusually clean mathematical intervention for isolating this question. What you lack is an empirical analysis that directly optimizes and measures its answer.

I would change the primary estimand before spending more compute.

## 1. Your current experiment is measuring the wrong quantity

Suppose schedules \(A,B\) have historically selected judges \(a,b\). Write \(V_j(A)\) for assessment utility.

Your matching-versus-swapping statistic is

\[
D=\frac{V_a(A)+V_b(B)-V_b(A)-V_a(B)}{2}.
\]

The consequential quantity is instead

\[
G=\frac{V_a(A)+V_b(B)}2
-\max_j\frac{V_j(A)+V_j(B)}2.
\]

This measures the benefit of schedule-specific recommendations over the **best single judge in hindsight**.

Importantly,

\[
G\leq D/2.
\]

Even a substantial positive matching advantage need not establish that different recommendations are warranted. One judge could dominate throughout.

Your reported mean matching advantages therefore imply upper bounds of approximately **0.005 and 0.055 percentage points**, respectively, on the corresponding realized average gains over panel-specific best fixed judges.

That is a serious negative result. It does not establish that consequential schedule dependence is absent. It establishes that your present procedure has not found it.

The P−H reversal does not rescue the argument. It establishes that schedule construction affects the relative value of two policies, substantially through changes in the historical baseline. It does not establish consequential selection among competitive judges.

## 2. The contribution I would pursue: a decision-theoretic formulation

Let \(S\) range over quartets, and let \(u_j(S)\) denote expected utility. Define \(\mathcal W\) as all distributions over quartets satisfying

\[
\Pr_w(i,k\in S)=\frac{6}{\binom n2}
\]

for every pair. This also fixes individual inclusion probabilities.

Define

\[
R^*=\min_{\pi\in\Delta(J)}
\max_{w\in\mathcal W}
\left[\max_j V_j(w)-V_\pi(w)\right].
\]

This is the smallest worst-case regret achievable by a fixed, possibly randomized, judge recommendation when every pairwise exposure is known but higher-order competition is unknown.

**This is a meaningful measure of what pair-balanced evaluation leaves unidentified for a decision-maker.**

There is a particularly useful equivalent formulation. Let \(x_{jS}\) be nonnegative joint weights on a recommended judge and a quartet. Require total mass one and each nonempty judge row, after normalization, to satisfy the pair-balance constraints.

Solve the linear program

\[
\max_{x,t} t
\quad\text{subject to}\quad
\sum_{j,S}x_{jS}[u_j(S)-u_c(S)]\ge t
\quad\forall c.
\]

By minimax duality, its optimum is \(R^*\). Each nonempty row gives a deployment distribution and its recommendation. The objective measures their collective advantage over every fixed judge.

This gives you both:

- **A diagnostic:** the most consequential ambiguity consistent with pair balance.
- **An intervention:** the minimax judge mixture when the deployment distribution is unknown.

Neither requires additional judge calls. The formulation generalizes beyond affine-plane schedules, which you should explicitly distinguish from this larger distribution class.

Your existing construction becomes considerably more interesting under this interpretation. For the two-judge case, the proposed 25-point individual range bound implies a **12.5-point sharp minimax-regret bound**: if the two extremal directional advantages are \(a,b>0\), optimal regret is \(ab/(a+b)\), and \(a+b\leq 50\) points. Your construction attains equality if verified.

That is a theorem about the cost of incomplete evaluation design, not merely a surprising combinatorial example.

## 3. The single decisive next experiment

**Run a prospective, history-optimized, assessment-frozen decision-value stress test on HELM Natural Questions.**

I would specify the following before accessing grades:

1. **Primary setting:** closed-book responses, question-only judging, all seven judges, all 31 systems. Use one fixed information condition so that the result cannot be attributed to changing what judges know.
2. Estimate all judge–quartet utilities using history. There are only 31,465 quartets.
3. Solve the LP above on history. If regularization or support constraints are needed, choose them through history-only validation.
4. Freeze all deployment distributions, mixture weights and corresponding recommendations.
5. On the 660 held-out groups, estimate their combined advantage against **each** fixed judge. Report the minimum of these advantages, with a valid one-sided lower confidence bound using paired group-level uncertainty.
6. Report the same frozen policy against H and O as practical comparators. Distinguish winning among judges from winning among deployable policies.

The crucial point is that assessment evaluates a **fixed historical witness**, not an assessment-optimized extremum. A positive population witness lower-bounds the true minimax regret. Historical optimization can overfit spectacularly, but it cannot manufacture a genuine held-out advantage.

Use the existing panels to develop this procedure and characterize instability. Do not count them as fresh confirmation.

### My success threshold

For a compelling empirical headline, I would require:

- A held-out gain of at least **1.0 percentage point** over the best fixed judge.
- A one-sided 95% lower bound above **0.5 points**.
- Evidence that the effect is not dependent on a pathological tie rule, one anomalous generator, or a small number of assessment groups.

One additional accepted answer per hundred questions, attributable exclusively to higher-order competition despite exact pair balance, is a scientifically interpretable effect.

**Failure:** a large historical optimum that disappears on assessment, or a gain confined to switching between weak judges that are dominated by a fixed alternative.

A failed witness does not certify small population regret. Establishing that stronger negative conclusion would require a credible upper-bound procedure accounting for optimization over distributions.

## 4. Why I would not lead with menu expansion

The nine-point deterioration is striking. The prospective sign predictions are valuable. But the supplied prior-work description already contains most of the conceptual ingredients: nonmonotonic selection, historical priors and deterioration from admitting additional systems.

Moreover, the curated shortlist loses to H, offsets substantially repair the problem, and the random-start comparison changes the conclusion. The principal explanation may simply be that a historically strong shortlist supplies a useful prior that an imperfect judge discards.

The registered evidence experiment is worth completing. A convincing evidence-induced crossover, absent under unrelated passages and robust to containment controls, could support a separate paper on when judges can exploit additional candidates. It would not, by itself, answer the original evaluation-design question.

Do not combine these into a sprawling manuscript about everything that can go wrong with candidate sets.

## 5. What could merit an oral or Outstanding Paper?

| Component | Assessment |
|---|---|
| Exact pair-preserving intervention | Strong conceptual foundation |
| Sharp simultaneous construction | Potentially excellent, pending verification |
| Existing real-world judge-selection evidence | Currently negative |
| P−H reversals and optimized score shifts | Useful supporting diagnostics |
| Prospective expansion result | Substantial but less distinctive |
| Decision-theoretic characterization and prospective witness | Highest-upside direction |

**Oral potential:** a verified sharp theorem, a tractable decision-relevant characterization, and a consequential prospective demonstration that pair-balanced evaluation can recommend the wrong judge even against the strongest fixed alternative.

**Outstanding Paper potential:** additionally establish that the framework changes evaluation practice across substantially different settings—ideally by providing useful, statistically defensible certificates of when higher-order competition matters *and when it can safely be ignored*. A single optimized Natural Questions example would not establish that breadth.

The novelty is not linear programming or minimax duality. It is identifying a practically consequential degree of freedom that survives exceptionally strong evaluation controls, quantifying its decision cost, and giving evaluators a principled response.

My proposed working title:

**Beyond Pair Balance: How Much Does Competition Structure Matter for Choosing an LLM Judge?**

The question mark is important. You have a credible reason to ask the question. You do not yet have the empirical answer.
