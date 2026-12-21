# A review plateau for accurate models, including a joint limit

Discovered while checking the frontier in 57. This is a distinct theorem giving an operational budget law for a single regression audit. It is a joint rare-error limit, not an interchange of the fixed-problem limits. No inference about representational forgetting. Need to check publications on rare-event two-stage sampling, paired validation, estimates from partially paired diagnostic studies, case-cohort designs, randomized phase information and active testing. The result is a minimax worst-case law over a class of *fixed* benchmarks with vanishing marginal error rates, not an estimate of each population's actual variance. Numerical checks to follow. No data in this note have been newly collected; preliminary 55 classification replays at n=70,000 motivated investigating the tiny-error case.

Let ε↓0, R=nε→∞, B→∞, and restrict the empirical error rates of both endpoints to ε(1±R^(-1/4)). The two empirical prevalences are not known exactly. Logs are iid fair side per case and its binary grade. Estimate t, the fraction 01, with worst MSE V over all fixed tables here. Every leading minimax risk below holds for full sequential, two rounds and one batch alike. All formulas use observed assignment randomness. Define a=B/n and c=B/R; write limits as α and k.

1. If c→0 then B V/ε²→1/4.
2. If c→k∈(0,∞), then n V/ε tends to
   H(k)=max_{0≤u≤1} [u+(1/k−2)₊u(1−u)]
        =(1−k)²/[4k(1−2k)] for 0<k<1/3, and 1 for k≥1/3.
3. If c→∞ and a→α∈[0,1], n V/ε→(1−2α)₊/(1+2α).
4. For the subclass of procedures exactly unbiased conditional on each log of each fixed table in this class, B V_cond/ε→(1−2α)₊/4 for all B→∞, a→α∈[0,1]. In particular, each additional review still helps conditional rules while the unrestricted risk is flat at ε/n through ε n/3 ≲ B ≪ n. At α≥1/2 the zero limit says smaller order only.

These results neither assume ε fixed nor require n ε² to diverge. Take n ε→∞ however slowly. The relative band R^(-1/4) can be varied if the truncation remainder is controlled. Necessity of the band: if counts were given exactly, the minimum-variance strategy could use the known total number of Y errors for free, eliminating the n-scale log uncertainty at extreme tables. No exact counts here.

## One-batch upper

By subsequence compactness take t/ε→u∈[0,1]. With K rows logged on side Y and M logged as Y=1 estimate t by (M/K) times the 01 fraction among min(M,B) simple random reviews there. If M=0 use 0, K=0 use uniform full table draws. Average over reviews first. The conditional expectation is the 01 frequency on the uniform Y side. Its variance given K is (1/K−1/n)·n/(n−1)·t(1−t). Conditional review variance is (M/K)²(1/B−1/M)₊ S² with S² the finite variance of the 01 bit among the M logs. Then K/n→1/2, M/R→1/2 and S²→u(1−u). These give the first two upper bounds, and the third if α=0. Uniform integrability after scaling follows on K≥n/4 since M≤2R and S²≤1, and off it by an exponential tail in n. First error after scaling B/ε² at c→0 vanishes. The maximizer in (2) is u=(1−k)/[2(1−2k)] until k=1/3 then u=1. There is no sharp change in a typical particular population's curve implied by the change in worst table.

For α>0 review all Y1 (M≤2R<B eventually), then up to B−M of the X0 logs. Combine the Y1 estimate with weight 1−w and the analogous X0 estimate with weight w=min(1/2,2α/(1+2α)), using a=B/n for implementation. Conditional on assignments their means are the 01 frequencies on complementary sides. Their weighted sum has variance after scaling n/ε converging to u(2w−1)², by the complementary sampling formula given K. Within X0 the 01 variance divided by ε tends to u in probability and is bounded on regular side counts. Only X0 has residual uncertainty asymptotically. It contributes u w²(1/α−2)₊. Maximizing the sum over u gives the claimed third value. Rare missing-side fallbacks may use uniform full-score samples, exponentially negligible.

## Lower against arbitrary adaptive estimates

At c→0, use the scalar checkerboard perturbation of the interior table with both margins ε and t=ε/2. Let the parameter θ add θ ε/2 times the checkerboard signed for increasing t. The initial log law is exactly fixed. Each conditional score at θ=0 has second moment ≤1 by the rarest product criterion, uniformly ≤1+o(1) over |θ|≤B^(-1/4). The cosine-squared prior on that interval costs O(√B)=o(B) information. Van Trees lower-bounds risk at the mean t under iid rows by (1+o(1)) ε²/(4B). The finite-sample mean has residual variance O(ε/n)=o(ε²/B). The L² triangle inequality and truncation below apply.

For 0<k<∞ fix u∈(0,1), table p=(1−(1+u)ε, uε, uε, (1−u)ε) in 00,01,10,11 order, and f the 01 bit. Let q=min(1,2k), take values

   v_01=2u+2(1−u)/q,   v_10=2(1−u)(1−q)/q,  v_11=−2u(1−q)/q.

Set h=v−f on these three cases and h_00=−Σ_{s≠00}p_s h_s/p_00=O(ε) for centering, v_00=h_00. Generate iid states at parameter θ from pθ(s)=p_s(1+θh_s), |θ|≤R^(-1/3). The prior information is O(R^(2/3))=o(R). One-case score hθ=h/(1+θh). Write S for the full prior plus transcript score. The trial likelihood factors into all first logs and conditional newly reviewed states, even adaptively. For the actual empirical target τ write η=E[τ|θ,transcript]. Completing a square and applying integration by parts gives

   n E(estimate−τ)² ≥ n E(τ−η)² + 2 E ∂θη − E S²/n.

At fixed θ, let q_ℓ(θ)=E[N_review,ℓ | θ]/(n mℓ(θ)). This is ≤1. With T_θ defined by these rates and law pθ as in 45, the three terms, averaging over θ and ignoring the prior information/n, are exactly

   <f,(I−Tθ)f> + 2<hθ,(I−Tθ)f> − <hθ,Tθ hθ>
      = 2<f,vθ> − <f,f> − <vθ,Tθ vθ>,   vθ=f+hθ.

This identity uses independence of unrevealed states given θ and the transcript, the derivative of their conditional means and orthogonal score increments. No regularity of the policy is needed. Divide by ε. The first two terms are 2u v_01−u+o(1). Common X0,Y0 logs contribute O(ε+a) to <vθ,Tθvθ>/ε because vθ is O(ε) at state 00, conditional means are O(ε) and variances O(ε), and common review rates are O(a). The rare logs have means 2u and 0 for Y1 and X1 respectively, up to o(1), with conditional variances u(1−u)(2/q)² and u(1−u)(2(1−q)/q)² plus o(1). Each rare log has probability ε(1+o(1))/2. As q_Y1+q_X1≤2k+o(1) and q_Y1≤1, the leading scaled energy is at most 2u²+2u(1−u)/q = u v_01. At k≥1/2 the X1 variance is zero to first order. All errors are uniform for the chosen fixed k,u. This proves the lower value u v_01−u = u+(1/k−2)₊u(1−u) before taking sup over u. If c→∞, a→0 just set q=1 in these calculations.

When a→α>0 use u=1 and v_01=2/(1+min(2α,1)), v_10=v_11=0, center h as before. The absent 11 state stays absent. At Y1, v is constant. At X0, only the review contribution has first-order size, at most ε v_01² min(1,2α)/2+o(ε), using the budget. Other contributions including Y0 and X1 are negligible. The scaled energy is at most (1+min(2α,1)) v_01²/2 = v_01. Substitution gives (3).

For all the priors each marginal error lies within half the relative band for large n. Binomial concentration gives excluded mass exp(−Ω(√R)). Clip any estimates to [0,2ε] without increasing risk on the intended class. The empirical τ has fourth moment O(ε⁴), since n ε→∞. Hence the average squared error from excluded tables is O(ε² exp(−Ω(√R)))=o(ε/n), even if log n dominates R. It is legitimate to lower-bound unrestricted worst-case risk by these experiments. Do not use this clipping argument under conditional unbiasedness.

## Conditional bound via the finite hypergeometric experiment

For the upper use a conditionally unbiased stratified sample: separately estimate the total regressions from the X0 and Y1 logs and divide their sum by n. Give Y1 min(M,ceil(B√ε)) draws, fill X0 with the rest up to capacity. For large n every nonempty eligible stratum has at least one draw. The Y1 contribution to B V/ε is O(ε B/ceil(B√ε))=o(1). The X0 contribution tends to u(1−2α)₊/4 by the hypergeometric variance formula. Use the same boundedness on regular assignments as above. The upper limit follows taking u=1.

For the lower at α<1/2 take T=round(R) cases of 01 and T of 10, remaining 00, and apply a uniform permutation. Conditional on the log, the only unknown states are among M logged X0 (exactly J of 01) and among logged Y0 (some 10). All 11 are absent. Their locations are independent uniform subsets of the corresponding sizes. Here J=T−#Y1, and the number of 10 among Y0 is fixed by T and #X1. Hold that law on Y0 fixed, compare J to J−1 within X0. Every completion is in the local class for typical logs, even at the adjacent count, and has a nonzero chance of producing this log. Thus a conditionally unbiased method has conditional expectation differing by 1/n between the two laws.

On typical logs M/n→1/2, J/R→1/2 and B≤M−J. Any adaptive transcript can be simulated from B ordered draws without replacement from M containing J positives, plus randomness not depending on J: feed successive bits when new X0 rows are queried, maintain known past values, and sample other strata separately. Let H be the draw count of successes, sufficient because the order given H is uniform. The derivative of the law with J−1 relative to J is

    L(H)=(J−H)(M−J+1)/[J(M−J+1−B+H)],
    L−1=[JB−(M+1)H]/[J(M−J+1−B+H)].

Cauchy implies conditional variance under J at least 1/(n² E_J(L−1)²). Using Var H=B(J/M)(1−J/M)(M−B)/(M−1),

    E_J(L−1)² ≤ [(M+1)² Var H+(JB/M)²]/[J²(M−J+1−B)²]
             = (1+o(1)) B/[J(M−B)].

Consequently B V_cond/ε≥(1−2α)/4+o(1) after averaging typical logs. This proof allows Bε to go to zero and uses only the requirement on the local class. The conditional restriction is a property under every log, not a minimax criterion conditioned on one log. Check the order of mixing and adaptive simulation and all algebra independently.
2026-12-15T07:27:09+00:00
