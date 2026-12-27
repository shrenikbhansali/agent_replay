# Can we infer the order from changes on strictly rated responses?

27 December 2026. **Exploratory** analysis after seeing the signed changes by exposure gap in the [margin check](v4_reference_curve.md). The visible generator strings sort nearly the same way as the original raw lists, so using generator names to infer order is trivial. The meaningful test is whether the *behavioral change* alone contains that ordering, given only groups of anonymous outputs and known training interventions. This is a scientific check with both fitted treatments in hand. It is not a claim of provenance detection from a single arbitrary model.

## Inputs and primary statistic

Retain the uniquely aligned strict H4 pairs, including all responses of generators that occur on at least 30 strict pairs. From the static enrollment screen 16 of the 17 generators meet the cutoff. Also report all 17, marking the four-occurrence source. Give the fitting routine only two opaque generator IDs per pair and their change in log odds between the two DPO treatments. Remove the possibility of exploiting string order in the assignment of IDs. Swapping both columns and the sign of the observation must leave the estimate invariant.

Fit one score $u_g$ per source, constrained to mean zero, minimizing

$$
\sum_i ((u_{a_i}-u_{b_i})-D_i)^2 .
$$

Here $D_i$ is the exact change in log odds of answer $a_i$ versus $b_i$, averaged over the three paired fits. It is reference invariant. Each strict pair carries one vote in fitting, without using either answer's score, generator name, raw list order or training frequency as a feature. The implicit model of an additive change per source will leave residual variation. Report explained square norm and do not interpret a high correlation of averages as accurate prediction of individual comparisons.

Rank by descending score. Count concordant unordered generator pairs out of 120 relative to the fixed training exposure order. Compare separately to the empirical raw-slot order and the mostly alphabetical rule in the raw data. Report Kendall's tau, every generator estimate, uncertainty from 10,000 shared prompt and training-fit bootstrap resamples, and an exact random-rank comparison using the permutation distribution of inversion counts (descriptive, given a fixed roster and unequal source frequencies). If the graph disconnects report the loss of support. No claim of a random population sample of 16 sources.

## Falsification and sensitivity

- Hold out every comparison between the two sources in turn. Fit on the rest, predict the sign on that edge. Count concordant pairs against training exposure and against known *raw source order* on the held rows. Also report how often the sign agrees with actual paired model movement and the out-of-edge squared error against a prediction of zero. This is held out **from the audit regression**, not from training. The [new DPO design](v4_hidden_order.md) is the separate intervention that withholds these pairs from DPO.
- Break down the fitted rank by seed. Check the same fit with sign of movement only, length-normalized margins, no clipping or direct generator mentions, a conservative intersection, and the H4 held-out ties alone. Where graph connectivity is inadequate do not manufacture rankings of missing sources.
- Contrast Released minus Soft, Soft minus Reversed, Random minus Soft and same-history seed differences. Also estimate unconstrained rankings from initial reference-relative shifts under each single adaptation, the public Zephyr checkpoint where its tokenizer agrees with the reference, strict preference labels and log token lengths. Single-model comparisons can reflect source quality. Compare treatment differences with these observational quantities. The inference target is a difference between experimental treatments, not a causal effect on a released checkpoint.
- Never select a threshold, exposure cutoff, orientation, generator roster or outcome by optimizing the reported agreement.
