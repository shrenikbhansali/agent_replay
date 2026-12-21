
## Stronger target after the two-level insight, before computation

Obtain the whole price curve. Put u=Nδ, ℓ=log N. Require a single acquisition strategy but separate estimators for .05 and δ. Minimize R≥1 such that both squared quantiles are at most R times the sequential minimax squared quantile for that level. I predict
- b=2, R ≍ max(N^(1/3), min(u, (N²/u)^(1/3))).
- b=3, R ≍ max(1, min(u, H)), H≥1 defined by √H log(2H) ≍ ℓ/√u, floored at one (equivalently 1+ℓ²/(u log²(2+ℓ²/u))). b=1 and b≥4 are N and 1. These curves peak at u≈√N and u≈logN/loglogN respectively.
This refinement would separate a true price of running a reusable audit from the role of the squared-error criterion.

Upper: whenever using R≥u use the bounded .05 design, trivial relative error suffices at the second level. Otherwise for two use x≈1/(16R), subgaussian verification at both levels, Markov on the absolute screen term (x√(u/R)≤u/N). For three use x=1/(16R), L0=floor(nx), h=min(floor(L0/2),W(ceil(4ℓ/log(2R))+2k)). Away from the cap overload probability ≤1/N². At cap verification is subgaussian at both levels. For m greater than the additive cushion D≤C√(uR), screen relative MSE is O(1/N). For m≤D screen relative absolute risk is O(D/N), sufficient by Markov for the prescribed two levels. Note this upper works for every level between δ and .05 as well.

Lower b=2 when R≪u and δ small. The median x≥c/R is forced by .05. With mean μ=a√(u/R) (fixed small a), the rare bound in 101 forces μ x≤Cδ hence R≥c(N²/u)^(1/3), else trivial. Lower b=3 whenever u≥1, R≪u and √(uR)log(2R)≪ℓ. Use μ=a√(u/R) and iid marks at all locations. A high-probability set of seeds and first transcripts has:
* fraction x≥c/R,
* m0≤Cμ under that law (restriction for likelihood comparison), and
* at most B=C' W√(uR) rows U untouched through the first two rounds and at most B noncurrent probes then.
Indeed, on too many U the final actions cost at most U on U since each earlier touched row costs at least one. Reapply the two-round rare bound conditionally on early responses with U in place of S. Restrict observed current hits off those rows to ≤Cμ with high probability. This would force failure probability ≥c p B≫δ for p=μ/n and C' large enough. Similarly if old probes through two rounds exceed B, the final number D of unqueried Y must exceed B. The sequential argument of 101 using an unlikely excess of zero marks or a subset of D qualifying unobserved Y locations then forces the same contradiction. Both bounds hold under the original prior with probability at least .95 by choosing C' sufficiently large. When B=o(Wℓ), pB=o(1). Failure need only be a half-count error given m≤Cμ. Choose a small independent of C', then choose C' large. The first two masks, hence U and the number of early probes, depend only on seed and first responses.

Choose exactly M=ceil(8B/W) uniform hits and iid marks everywhere. Conditional on m0 and first transcript having k hits, the fixed-count likelihood ratio in 99 is at least (c/R)^M because x≥c/R and M=O(ℓ), R≤u≤ℓ². Under this alternative the M−k remaining hits are uniform over S1 current rows. At most B were touched by old calls alone, hence no such hit with probability 1−o(1). Now total weighted marks seen on any hits are ≤U/W much smaller than M. At least half the coordinate weight has ≥M/2 fair marks unseen, so probability ≥2^(−M) of gross error even conditioning on full Y. This contradicts required δ=u/N with target relative error o(1) and √(uR)log(2R)≪ℓ. Thus H is necessary. Need explicitly state subsequence logic and cap arithmetic.

Selection of the confidence parameter is fixed before seeing the table and errors are marginal. Do not advertise a guarantee at a data-dependent confidence level. For a single chosen δ there should be a confidence interval of comparable minimax width normalized by true m. For ρ small, use the same screen estimator for m with R=Q, upper m by q/(1−ρ) on its event, and the multiplicative bound q≤C m always. If upper radius constant, use all Y and interval [0,m]. For reuse distinguish fixed query masks, fixed estimators and confidence sets. Verify carefully before including.

2026-12-15T12:09:04+00:00
