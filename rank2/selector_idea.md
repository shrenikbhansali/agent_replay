# Screen with a pair, finish a random prefix

**Recommendation.** Prepay two reads per judge on a moderately larger sample than EARLY typically finishes. Predict the K-slate grade for each judge from those scores and known grades. Spend the remaining calls finishing uniformly permuted rows exactly. Correct *only the prediction errors*. If every screened row fits, continue EARLY on fresh rows. This uses the entire budget except possibly a final unusable fragment. It needs no assumption that pair accuracy ranks judges correctly.

## Implementable rule

Fix one random ordered K-slate on each of n prompts and cache duplicate texts within each judge and row. Assume repeated texts agree in grade. Let Y be the vector of actual highest-score grades, integrating uniform top ties. Work on the L mixed rows, adding the known homogeneous contributions and weighting by L/n at the end. For J judges, total cap B and screen size M ≤ L, reserve \(B-2JM\ge J(K-2)\), preferably twice that for variance estimation. Freeze M before sampling rows.

1. Screen a uniform size-M sample without replacement. Read the first pass and failure on every judge. Set prediction f to Y wherever this already certifies the grade. Otherwise use a frozen pilot predictor. No pilot is necessary. With P passing slots and first-pair credit X in {0, ½, 1}, use \((P+2X-1)/K\). For distinct candidates and a uniform random strict order this is the exact conditional expectation given the pair winner. That winner is twice as likely as an untested slot to be maximal. The tie interpolation is a heuristic.
2. Among the H rows still needing any scores, finish a fresh uniform random permutation using exact integrated EARLY on each judge. Keep the longest complete prefix of length R. Interrupt the next row at the cap and discard its unfinished residual. Never bypass a costly row. When \(R<H\), return
   \[
   \widehat\theta=\bar f_M+\frac{H}{M}\overline{(Y-f)}_R.
   \]
3. When all M fit, continue exact EARLY on a uniform permutation of remaining mixed rows until the cap. Return the mean Y of all completed rows. Select the largest estimate with independent tie priority. Avoid clipping estimated values before analyzing unbiasedness.

For replay.cpp, mixed membership is known before spending anything. The first two scores are shared with EARLY. The incremental row cost is the sum over judges of EARLY cost minus two per judge. A two-call certificate is detectable from the pair and grade multiplicities. For a minimal bank-only version use X from PAIR and freeze a pilot slope multiplying \(X-1/2\) in place of the default \(2/K\). The simulator can replay costs but must never consult hidden costs to select rows. Unlike CORRECT, screen and correction samples are nested, certified rows are removed from correction, and both sample sizes can exploit realized savings.

## Why the hard cap works

**Random-prefix lemma.** Fix arbitrary finite row values and costs, possibly perfectly correlated. Uniformly permute the rows and retain the longest prefix N whose summed cost fits a fixed budget. Suppose at least m ≥ 1 always fit. Conditional on the unordered retained set and ordered suffix, every internal permutation of that set is equally likely. Its total cost and the cost of the first excluded row determine the stopping event. Thus the mean of the retained set is the conditional expectation of the mean of the first m. It is unbiased and improves every convex loss in expectation. No iid assumption is needed. In particular plain EARLY already has this property when it uses a uniform full-cohort prefix and guarantees a completion. Value-dependent skipping, cross-row caching or elimination need separate arguments.

Apply this lemma inside step 2 conditional on the complete screened set. Whether all M fit is invariant to order. On failure the corrected estimate has conditional mean \(\bar Y_M\). On success let T count completed rows including extras, and put T=M on failure. In a uniform full permutation, T is the larger of M and the prefix length for ordinary EARLY. Its unordered retained set again has uniform internal order. Consequently both branches together estimate the mixed mean without bias. Extra rows improve every convex loss over always stopping at M, by conditional averaging on the success event. Averaging over initial slate draws also gives unbiased utility for uniform K-subsets of each prompt.

**Finite guarantee.** For any fixed judge contrast let \(S_Y^2,S_e^2\) be mixed-population sample variances with denominator L−1 for Y and \(e=Y-f\). Take a fixed rowwise predictor including exact certificates. Put \(m=\min(M,\lfloor(B-2JM)/(J(K-2))\rfloor)\), using m=M for K=2. Then

\[
\operatorname{Var}(\widehat\theta)\le
(1/M-1/L)S_Y^2+(1/m-1/M)S_e^2 .
\]

The right side is the exact variance of screening M then correcting an ordinary uniform subsample of m. Conditional on the screened set, generate that subsample by drawing its hypergeometric count of unresolved rows and taking that many from the unresolved permutation. They fit within R, and certified errors are zero. Conditional averaging over the count and internal prefix order gives step 2. The extra-row improvement then proves the bound. For an inferior judge with mixed gap d to the best and contrast variance bound V, the probability of selecting it is at most \(V/(V+d^2)\) by the one-sided variance inequality. Sum these bounds weighted by gaps for a regret bound. The guarantee concerns the fixed slates. Unseen-prompt regret and superiority to EARLY on every panel do not follow.

**Pilot choice.** Minimize the displayed bound over feasible M using independent pilot estimates, summing variances across prespecified close judge contrasts. For a linear predictor without certificate overrides, the optimal common slope is the summed contrast covariance divided by summed pair-contrast variance. A continuous interior solution has \(M/m=\sqrt{(K-2)(S_Y^2/S_e^2-1)/2}\). Screening beats fixed full-slate sampling in the continuous bound when the residual variance reduction exceeds \(2/K\), subject to frame and budget constraints. For a realistic comparison, estimate the actual reduction with the same prefix replay on pilot data, include plain EARLY as a candidate and lock the choice before testing. Charge pilot acquisition if it is required by the policy.

## Variance diagnostic and checks

For any sample of at least two guaranteed completions the prefix sample variance is unbiased for the population variance, by the same internal-permutation argument applied to a two-row squared difference. For a prefix of N from D, the mean has variance \(E[(1/N-1/D)S_N^2]\). To see this, decompose the variance of the first two rows' mean conditional on the retained set and subtract its conditional sampling variance. Thus an unbiased conditional-on-slates variance estimate is

\[
(1/T-1/L)\widehat S_{Y,T}^2
+\mathbf1_{\{R<H\}}(H/M)^2(1/R-1/H)S_{e,R}^2.
\]

On failure reconstruct the first sample variance by summing squared Y differences over unordered pairs and dividing by M(M−1). Multiply observed known–unresolved terms by H/R and unresolved–unresolved terms by H(H−1)/(R(R−1)). Internal permutation symmetry proves both weights. Omit nonexistent terms. Multiply by \((L/n)^2\) for the full mean. This diagnostic excludes initial slate randomness and is not itself a confidence bound.

[selector_idea.py](selector_idea.py) is an oracle-only implementation. Run `python3 -B -m unittest rank2.test_selector_idea` from the repository root. The tests enumerate small sampling orders and compare both estimated means and variance estimates to their true randomization moments, including an inaccurate predictor, ties, caches, partial completion and exact extension.
