# What does a second verified answer buy?

Developed after the seed-11 pilot of 16. These are proposed results with explicit assumptions. Prior work already establishes the qualitative row-space test. The candidate contribution is a sharp audit budget law and its application to changes in policy and scoring criteria. Check exact sources and further novelty before circulating.

## Model

Take a finite corpus of n cases. Fix all x, model predictions, candidate policies, supports Ωᵢ and scores fᵢ on those supports. In the pair application ωᵢ is the unknown pair of gold actions at xᵢ, and the score can be joint success, a difference between frozen models, a success numerator restricted to changes, or that numerator minus a target times the change indicator. The estimand τ = n⁻¹Σ fᵢ(ωᵢ) is the finite-corpus mean. There is no stochastic case sample in the risk below. Accuracy ratios are separate from the linear estimand.

For each case a known column-stochastic matrix Aᵢ produces one inexpensive observation Lᵢ ~ Aᵢ(·|ωᵢ), independently across cases given the fixed unknown vector. At most B integer full reveals are allowed after inspecting all logs and earlier answers. A full reveal on i returns the state ωᵢ or enough to evaluate fᵢ and all needed logged-action probabilities there. Allow arbitrary randomized, biased and adaptive estimators. The unknown vector is unconstrained across i. Let R_B denote minimax root mean squared error over these vectors, with only design randomness inside the risk.

Define

    δᵢ = min_h || fᵢ − Aᵢᵀ h ||∞,      d = n⁻¹ Σ δᵢ.

For each i choose any minimizer hᵢ, with smaller worst-case one-log variance preferred. Put H² = n⁻² Σ max_ω Var[hᵢ(Lᵢ)|ω] and D² = n⁻² Σ (range fᵢ)²/4. Rows/columns with impossible observations may be removed. These constants are computable without revealing the hidden states.

## Candidate sharp sandwich

    max(0, d/(1+√B) − D) ≤ R_B ≤ sqrt( d²/(1+√B)² + H² ).

For bounded alphabets, bounded scores and uniform endpoint logging on a pair graph, H,D=O(n⁻¹ᐟ²). With d bounded away from zero and B=o(n), the leading constant matches, including a fixed budget. This is an *absolute* sandwich otherwise. Never assert a relative approximation when d vanishes or the finite-corpus remainder dominates. The price d may be zero. This does not imply exact recovery for a fixed first-label realization. Conditional on the *given* first labels, the graph usually admits unresolved assignments.

### Achievability

Start from the average of hᵢ(Lᵢ). The remaining expectation error is the mean m of residuals rᵢ=fᵢ−Aᵢᵀ hᵢ, bounded by d. When d=0 or B=0 return the first term. Otherwise sample B independent indices I with replacement with probabilities pᵢ=δᵢ/(n d), independent of all logs. Reveal only once per distinct index and use the saved value on repeats. Each W=r_I(ω_I)/(n p_I) lies in [−d,d] with mean m. Conditional on the true fixed corpus the W draws are independent, also independent of the first-record noise. Use the first term plus γ times the sample mean W, γ=√B/(1+√B). Risk of the correction is at most

    γ²(d²−m²)/B + (1−γ)²m² = d²/(1+√B)².

The other term costs at most H². Without shrinkage the estimator is design unbiased with risk bounded by d²/B + H² for B≥1. Query cost never exceeds B. This proof does not provide finite-sample optimality for a particular real corpus. Use learned forecasts and compare variance at matched rates.

### Lower bound against adaptive audits

In finite dimensions duality gives

    δᵢ = max { yᵀ fᵢ : Aᵢ y=0, ||y||₁≤1 }.

A nonzero optimum has positive/negative parts of equal mass 1/2 since columns sum to one. Rescale these parts into two probabilities Pᵢ+,Pᵢ− with identical logged distributions and mean-score gap 2δᵢ. At zero distance take identical degenerate probabilities. This step is also the usual indistinguishable-worlds argument.

Put a prior on t ∈ (0,1). Given t generate independent signs Sᵢ with P(+)=t and then ωᵢ~Pᵢ^{Sᵢ}. The whole first log is independent of t and of the signs. For any adaptive procedure, simulate it using only B i.i.d. signs from the same t. First generate the logs from their common laws. Upon a first request for index i, consume the next unused sign and draw its state from Pᵢ^{Sᵢ} conditional on that index's already simulated log. All conditional distributions are known and t-independent. Reuse the same state on repeats. This gives exactly the procedure's transcript distribution at every t, including randomization and stopping. Thus even with arbitrary adaptive choices its information about

    E[τ|t]=c+d(2t−1)

is no better than B Bernoulli draws. For B>0 choose the symmetric Beta(a,a) prior with 2a=√B. The posterior mean minimizes squared error and the expected posterior variance of 2t−1 is

    2a / ((2a+1)(2a+B)) = 1/(1+√B)².

Equivalently derive this from the total variance formula for a beta-binomial experiment. For B=0 use the equal two-point prior at t=0,1. Since E[(τ−E[τ|t])²]≤D², the reverse triangle inequality in joint L² gives the lower bound for the actual target. Worst-case risk dominates Bayes risk. The posterior-variance identity is classical. The reduction to indistinguishable worlds at the audit-unit level is the point.

## Bipartite correction graphs

When either original or edited action is logged equiprobably, an outcome is an edge e=(u,v) and Aᵀh=(h_L(u)+h_R(v))/2. The radius equals the maximum absolute alternating score sum around a simple cycle divided by its length, with zero on a forest. For one direction, on each cycle alternating sums cancel all vertex contributions. For the reverse, set φ_L=h_L/2, φ_R=−h_R/2. The error constraints are difference inequalities φ_L≤φ_R+f_e+δ and φ_R≤φ_L−f_e+δ. A solution exists iff the directed network has no negative cycle. Every simple cycle is exactly a tested alternating sum (a backtrack has weight 2δ). Shortest paths from a zero-cost auxiliary source supply a solution. Paths may be taken simple, so |h|≤2(|V|−1)(||f||∞+δ). On a single predicted edge the radius is 1/length of the shortest cycle containing that edge or 0 if none exists. Thus a joint-correctness contrast can have zero cost even on a cyclic policy graph. For an observed endpoint conditioning on the first draw and demanding *exact* finite accuracy, a second label is necessary and sufficient exactly when f varies over incident edges. This stronger finite criterion and the possibility of unbiased one-label estimation must be distinguished.

## Training versus checking

For a paired CE objective plus λ/4 times ||p₁−p₀−(Y₁−Y₀)||² with one-hot Y, differences in the objective between two parameters and all parameter derivatives are additive on endpoints. The unknown squared target difference cancels. With uniform logged assignment D one unbiased score for the parameter-dependent part is

    CE(p_D,Y_D) + λ/4 ||Δp||² − λ(2D−1) Δp⋅(Y_D−b),

for a fixed action vector b independent of D. The training run uses uniform b. This requires both *model prompts* and one verified action. Under fresh assignments it also gives an unbiased stochastic gradient at fixed parameters. This is a standard inverse-propensity identity. Gradient clipping, adaptive optimizers and reusing assignments after updates do not preserve equivalence of trajectories. A pointwise paired correctness or selective numerator is usually *not* additive. No claim that all learning is easy or that optimal pairwise 0–1 risk is learned this way follows.

## Working-reference estimator

For costs proportional to n the worst-case remainder matters. Keep design unbiasedness at each feasible pair. Given a reference distribution μ positive on the entire support, endpoints j of edge e sampled with probability 1/2 and audit rates q_j, let T be the operation on edge functions that takes conditional expectations given the observed data (possibly audited) and then averages over the observation process at each edge. On an audit the pair is known. Otherwise the estimate only sees j. Then

    T z(e)=½ Σ_{j∈e} [(1−q_j) E_μ(z|j)+q_j z(e)].

Solve Tz=f and use E_μ[z|observed data]. This is unbiased even under a wrong reference by the design constraint. Any competing unbiased score differs by a random variable h with zero mean given the edge, orthogonal to the proposed score under μ since E_μ[h E(z|data)]=E_μ[h z]=0. This proves minimum reference second moment and shows why AIPW, which insists on unbiasedness after conditioning on *which* endpoint was logged, need not be efficient. Feasibility is checked before use. At constant audit rate p>0, T=pI+(1−p)P where P averages the two conditional projections. If f has coordinates c_k in an orthonormal eigenbasis of P in L²(μ) with eigenvalues λ_k, minimum mean conditional variance under μ is

    Σ c_k² (1−p)(1−λ_k)/(p+(1−p)λ_k).

Only the zero eigenspace diverges with 1/p at a fixed graph and reference. At p=0 this score exists iff f lies in the row span. The weighted squared residual controlling reference risk and the absolute uniform distance controlling minimax risk are different. Data fusion and efficient estimation also use projection and inverse operators. Do not claim the inverse itself as a novel technique.

## Verification plan

Check every nonempty subgraph of K₃,₃ with each indicator, including trees and all cycle lengths. Check the dual certificate and a separate numerical LP on random real contrasts. Enumerate small beta-binomial minimax risks and the adversarial transcript property. Check conditional unbiasedness, exact risk and variance accounting on actual outcomes. For fixed budgets compare to matched uniform and ambiguity-only audit. Pre-specified empirical tables for reference scores remain those of 16 and 19. Do not choose which score to claim by observed performance.
2026-12-15T04:03:24+00:00
