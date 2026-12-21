# Proportional follow-up before calculating the empirical table

Checked the binary result in 46 by exact rational tangents at seven distinct fractions from .02 through .90 and a coarse floating-point grid over the two weights. Use 2/5 as the example with weight chosen before the grid. The word "Lipschitz" in 46 was an unneeded conjecture, removed in the paper. All we require is upper and lower semicontinuity in the indicated directions. There is no conclusion about growing menus in the proportional case.

## Second solver

Use x²=λ. The primal for Q_α(m) is a rotated-cone program with q shared, a separate b per metric in the last perspective expression in 45 and a dual variable for each fiber supremum under each metric. For known laws ν replace the fiber supremum by its actual linear moment. For C_α(m;x) use x-scaled metrics and put the fiber supremum OUTSIDE the sum. This last rule holds because at a fixed λ one may use Sion to exchange sup_ν inf_q,b, with the cost expressed in m and positive interior designs. For the unknown mixture C_α(m), first exchange min_q max_j for a mixture at fixed ν, then maximize over all mixtures and laws. Let H(x) denote the resulting common value before maximizing over x and in squared units.

For a dual, put P_j=λ_j ν_j, U_j=P_j z_j, where z maximizes the expression for V in 45. A P_j=λ_j m. In the fixed direction version use P_j=λ_jν with a common ν, and in the fixed-law version take the ν as given. Componentwise variables E≥U²/P and D≥(A U)²/(A P). At each type define gains g=Σ_j(A E_j−D_j) and constant d=Σ_sj(2f U−f²P)−Σ_ℓj D. The review-rate minimum of Σ_t w_t(d_t−q_t·g_t) has dual

    max_{c≥0} Σ_t w_t [d_t−Σ_ℓ (g_tℓ−c m_tℓ)₊] − α c.

Optimize this jointly over the witnesses. Equivalence follows by Sion with compact q for the fixed-law and batch perspective suprema, or with a compact interior restriction first and then taking limits. For the direct Sion argument eliminate the partial domains of the perspectives by keeping E,D as finite feasible variables with the closed rotated-cone inequalities. For all rates in [0,1] every term multiplying a lower-bounded epigraph variable has the correct nonpositive coefficient including at the boundary. The expression has affine continuous dependence in the lifted variables and in q. The actual calculations use two independently specified primal and dual programs and a linear program that reevaluates the achievable primal variance.

## Angular bound for two objectives

Subtract constants from each score first (per type and metric), and let a_j(ν) be the type-weighted second moment of metric j. Write A₀ for the maximum over j of the weighted worst squared half-ranges. For fixed laws the infimum over q of Σ_j x_j² Σ_t w_t V plus Σ_j a_j(ν) x_j² is convex in x since b in the primal is also free and each perspective involves only affine arguments when the scores are scaled by x. It is homogeneous of degree two. On an arc from u to v of width δ in the positive unit quadrant write x=cu+dv with c,d≥0. Thus before the maximum over common laws the value at x is at most

    (c+d) [c H(u)+d H(v)] + cd Σ_j a_j(ν)(u_j−v_j)².

Use c+d≤sec(δ/2) and cd ‖u−v‖²=(c+d)²−1. So H(x)≤max(H(u),H(v)) + [max(H(u),H(v))+A₀] tan²(δ/2). Intervals with largest upper bound are bisected first. Report numerical, not rigorous bounds when endpoints are from cones.

## Empirical prediction

On the 88 cells in 42 and the primary 7B grade comparisons in 47 compute G²,C²,Q² and optimizer diagnostics at α=.02,.05,.1,.25. At fixed α, a q=2 expert comparison may have a gap in principle. With both metrics closely aligned on ties, I expect only small gaps in the two NLLB comparisons at all four fractions including q=3. The 2% Q²/C² ratio should remain within 10% of the sparse multiplier in every primary NLLB cell. This is worst-case risk conditional on expected marginals, not a count of labels saved in this budget regime. Solver failures and narrow differences are reported as such. Independently evaluate the known-law criterion G on the same full laws as an exploratory limit and log that it could not be used by an estimator. The choice of these questions follows the observed sparse and sensitivity results, preceding the transfer of the proportional solver to any empirical data. CPU jobs at most 20 minutes.

## Test log

7760189 provides rational enclosures in results/fraction_cert.csv. 7760211 passed the seven binary tests but encountered an absolute product residual −2.07e−6 on a random 2% case where the second moment was 132. 7760222 reproduced the residual and found a second discrepancy of 1.4e−4 for a reference law with zero cells. src/prior/fraction_cone_v1.py retains the original. The updated code rescales the cones using the known review fraction to improve conditioning and removes absent states only in the known-law design where a positive-rate solution extends by the pointwise constraint on all missing states. 7760231 passed the same checks under the original tolerances. Warnings are retained in the logs.
2026-12-15T05:48:31+00:00
