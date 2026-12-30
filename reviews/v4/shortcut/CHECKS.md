# Two feasibility checks for the 30-fit proposal

These are my planning calculations from the existing records. The reviewers received the underlying proposal without these notes. No new outcomes are reported.

## How much can the pilot resolve?

The [MATH development screen](../../../prereg/v4_math_screen.md) set aside 160 calibration and 480 evaluation questions. For illustration, suppose each evaluation problem gets one pair from Granite and one from Phi. For two conditionally independent draws from one solver with the same per-problem probability p of passing, the probability of exactly one pass is 2p(1−p), at most 0.5. Even 960 pairs would yield at most 480 **expected** conflicts under that model. With independent sampling between generators given the problem, at most 360 questions in expectation would have any conflict. This is an expectation bound, not a cap on a realized count. Shared problems still require clustering.

For an illustrative 20% conflict rate, one solver contributes about 96 pairs. In a simplified paired binary comparison with 10% discordance, a near-zero effect and independent pairs, the approximate 95% half-width is 1.96 × √(0.10/n).

| Independent pairs | Illustrative half-width |
|---:|---:|
| 96 | 6.33 pp |
| 192 | 4.47 pp |
| 480 | 2.83 pp |

A 2.5 pp paired effect at 80% power would take about 1,255 independent pairs under that rough approximation, using (1.96 + 0.84)² × 0.10 / 0.025². This is **not a power analysis for the actual five-arm design**. Averages across fits and displays, correlated questions, ties, noninferiority requirements and separate claims change the variance. Neither rate is observed. Estimate support first, then use paired outcome records for design-specific uncertainty. A large endpoint effect could be visible in a pilot which is inconclusive on a naturally small effect.

## What information might remain in the writer?

The earlier [two-order study](../../../prereg/v4_two_orders.md) measured the writer's preference for the two candidate continuations at their first differing token. In the [campaign record](../../../CAMPAIGN_V4.md), averaging **logit differences before deciding** improved first-seed APPS conflict accuracy over deciding separately by 6.12 pp for Qwen and 0.98 pp for OLMo. The setting and writers differ from the proposed ones. This motivates a falsifier, without forecasting the new effect.

Use the same four crossed displays already planned. Keep candidate identities fixed. At the first differing token of the two proposed solutions, condition on the same shared answer prefix including the termination convention. Average the logit margin for solution A over B across both physical orders and both label assignments **before** choosing. Score this diagnostic against the verified passer. Compare its paired change with the change in free generation and isolated judgment. Report unavailable, identical and tied cases explicitly. It costs additional forward evaluations and no new fits.

If the margin equals a content term plus a signed slot term and a signed label term, the balanced average cancels the latter two. If the balanced readout still orders answers correctly while the other interfaces deteriorate, a claim of lost ability needs stronger evidence. If all three deteriorate, simple additive offsets look less plausible. This constrained readout can miss knowledge expressed elsewhere, particularly when neither answer token is likely. It cannot establish erasure or mediation.
