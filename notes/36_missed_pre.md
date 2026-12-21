# A natural two-metric instance with a strict adaptation gap

## Question and predictions

Follow-up to WMT 24, 25 and the result in 30–35. The released major-flag transitions and most primary budget results have already been seen. The following operational metrics, severity distributions and pilot experiments have not been scored. Train the proxy on WMT22, as in 24. For the same old and new translation, predict an ordered translation grade (0 no tagged error, 1 minor only, 2 major or critical) using the largest of three model probabilities. Set D to the direction of the *predicted change in grade*. Positive means worse. Evaluate two failures on the common paired corpus.

1. Missed damage. The expert grade got worse and D≤0.
2. Missed improvement. The expert grade got better and D≥0.

Both are fractions of all cases. This does not condition on the unknown number of changed cases. An expressed tie misses either kind of change. For a paired assessment, simulate retaining only one random human grade for each source and purchasing the other at a fixed cost. Frozen scores, proxy, assignment scheme and units. Each audit answers both questions. In the binary comparison coarsen each expert label to its major-error bit but keep **exactly the same predicted groups** to isolate the channel/metric change. Also allow an alternate label panel in which D comes from an independent deterministic source. No artificial balancing for the primary experiment. Primary WMT23 NLLB_Greedy vs NLLB_MBR_BLEU, en→de and zh→en, 1B 11/23/47 and 7B 11. Include the GPT4 and WMT24 alternatives in 24. No assertion of an actual rollout, causal quality or independent ratings.

Primary hypothesis: all three D types have nonzero mass on the NLLB pairs, yielding C<Q for three-level outcomes and C=Q for coarsened outcomes. Even a strict ratio can be tiny. At practical budgets expect real pilot overhead to hurt at the 2% cap in at least one language, and visible discrepancies between the sharp leading factors and the actual human-grade error. Include b=0 pilot and full-label oracle for comparison, SRS, ambiguity and conditional baselines. Estimate errors at .02,.05,.10,.25 and show fixed count contours, objective by objective. Include simple pilot predictors, a law-calibrated variance allocation and a design estimating the unobserved joint law together with log-marginal control variates where useful. No tuning on the data. Add HelpSteer2 using original helpfulness vs correctness grade on the same response, coarsened to (0–2, 3, 4), and predictions coarsened analogously, with a pure binary ≥3 evaluation holding predicted groups fixed. For preference protocols the ternary scale orders first, inconclusive, second. WMT is the scientific anchor. CPU allocations of 20 min per worker for analysis.

## Exact calculation to verify

For a q-level ordinal label x on one side and y on the other, let z=(y−x) mod q. Then

    1[y>x]=(y−x)/q + g(z),       1[y<x]=(x−y)/q + g((−z) mod q),
    g(0)=0,  g(z)=1−z/q  for z>0.

Subtract the additive term. On q=3 the two-vector of residual scores before any constant correction can only be (0,0), (2/3,1/3) or (1/3,2/3). For q=2 it takes (0,0) or (1/2,1/2). For any z a uniform x gives uniform logged first symbols regardless of z. The vector radius therefore equals the radius of the smallest enclosing ball of the scaled residual points. Applying the additive expression plus the ball center achieves this radius; uniform shifts force a common mean of any first-label score across shifts, proving equality. The scalar radii are r₃=1/3 and r₂=1/4. For both metrics at a tie and λ for the first coordinate, the vector distance for q=3 is R(λ), the triangle radius after scaling coordinates by √λ and √(1−λ). Writing p=λ(1−λ),

    R² = (1+3 max(λ,1−λ))/36  for max(λ,1−λ)≥2/3,
    R² = (4+9p)/(324p)           otherwise.

The first is a diameter and the second is a circumcircle. R(λ)<1/3 on the open interval. For q=2 it is constantly 1/4. Write a,b,c for proportions D<0, D>0, D=0. The fully adaptive leading coefficient is

    C = max_{λ∈[0,1]} [ r_q (a√λ + b√(1−λ)) + c R_q(λ) ].

The sharp batch constant Q equals the log-blind constant D_blind=r_q[√(a²+b²)+c]. Every coordinate-specific hardest pair of shifts (0 and ±1) has the same first-log law (uniform), even across types. The batch prior argument of 30 applies with amplitudes r_q times the two activity indicators, additive state means constant in expectation across shifts. No prior can be identified by a one-batch planner. Thus if a,b,c>0 then C<Q for ternary, and C=Q for binary no matter what. The gap can be sub-percent. The bounds are minimax over possible grades at these fixed type counts, not an empirical claim about a gain in every population.

## Robustness

Check the piecewise formula against independent multiple-score conic fits and the batch dual at uniform log distributions. Report a numerically certified interval for the one-dimensional maximum, using trig parameterization λ=cos² θ with a known Lipschitz bound or analytic optimization. Raw model competence and tie frequencies matter. Estimate the case-conditional risk of the competitive transfer methods separately. Use the one-wave and pilot estimates prospectively and show where the pilot wins or loses. Never use a bootstrap over approval outcomes as a substitute for fresh data.
2026-12-15T04:57:36+00:00
