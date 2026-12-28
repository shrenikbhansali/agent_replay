# What fraction of the training signal actually sits at the first difference?

**28 December 2026, 17:48 UTC.** A new diagnostic after the [writer review](../reviews/v4/branch/claude-initial.md). The matched-mask performance results are known. No model gradients or per-position losses have been measured in this diagnostic. This does not turn an existing performance comparison into a prospective forecast.

## Population and evaluation points

Reuse the entire [token-credit experiment](v4_token_credit.md) at seed 142701, both 7–8B writers and both training domains. Instrument the exact rank-16 LoRA coordinates at initialization. The second point is the end of a new fit of the **symmetric** policy. Use a common parameter vector at each point for every contrast. Check the initial adapter digest against the archived fit, report any differences in the final one, report each writer and domain separately. First complete all four initial measurements. Repeat seeds only if needed for a later intervention. Do not pick hard examples or remove near-zero gradients.

## Measurements

Use the full scheduled teacher-forced rows including the common examples. At symmetric credit, report total negative log likelihood, token count and mean loss for single winners, common prefixes of ties, the first difference $j$, the next token where present, and all later tokens, including termination. Report the share of loss at $j$ over *all* targets, among ties, and among the positions eligible for a contrast. Separately report the signed F minus L loss at those positions. Raw uncertainty and treatment effects have different denominators.

For each four-row tie $u$ take the gradient of half the F minus L loss on each of FIRST, NEXT and the full suffix after $j$. Use the original eight-sequence batch denominator. The gradient is with respect to all trained adapter entries at the same parameter vector, before clipping or optimizer updates. Under teacher forcing the prefix contributes exactly zero to all these contrasts. Signed changes need not have high cross entropy. At the branch the softmax normalizer cancels for each presentation, so the signed loss can also be computed as a difference of two logits. Check this on every tie.

Report $\|\sum_u g_{ju}\|$, $\|\sum_u g_{Tu}\|$, their cosine and the share $\|\sum g_j\|/(\|\sum g_j\|+\|\sum g_T\|)$ for suffix $T$, also replacing $T$ by NEXT. These are shares of a sum of two norms, never percentages of a vector. Also report the sum and RMS of per-tie norms, split-half directional agreement using alternating ties, and norms after grouping ties by update. This distinguishes many large but incoherent suffix gradients from a larger net gradient. No identification of an optimizer trajectory follows from these local measurements.

## Decision

A FIRST share above 80% at initialization makes numerical dominance plausible on that panel. Do not describe the result as surprising on the basis of token counts. Below that, simple norm dominance is a poorer explanation but remains possible. If the controls carry usable signal, follow with a *new* comparison in which suffix intervention strength matches or exceeds FIRST at initialization, with matched input strings, token totals and base credit. Require intervention effects on disjoint evaluation problems. In all cases the more ambitious evidence-use claim requires targets that cannot be copied and separate competence tests.

## Identifying a challenging single later token

**17:50 UTC, before any diagnostic run.** The [other reviewer's proposal](../reviews/v4/branch/codex-beyond.md) sharpens this test. On a tie with at least one later position $k$ present and different in both answers, choose the position with maximum sum of the four symmetric unweighted loss terms at initialization (earliest on a tie). This choice uses teacher-forced training examples only. Track its signed contrast as well as FIRST, NEXT and the full suffix. Report eligibility and FIRST on the same subset. Use the initial choice at the later checkpoint. Later comparisons must keep ineligible ties symmetric in every group. We may identify a design from these diagnostic measurements, but must fix it before training those policies.
