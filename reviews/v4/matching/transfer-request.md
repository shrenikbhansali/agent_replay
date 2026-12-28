# Technical discussion of a revision under review

The earlier paper and discussion are included for context. Address the new results below as an independent ACL reviewer. Please assess this as a technical follow-up, with no new numerical ratings. Do not assume the new claims are correct. Look for a counterexample, a dependence assumption, a rounding error, a source of selection bias, or a gap between theorem and implementation. If you cannot run anything, distinguish static checks from execution. Do not use tools, external data or other files.

## Question from the review

You asked whether a distribution chosen using one measurement transfers to independent measurements of the same answers. We have now held the roster, target, choices, prompts and answers fixed and recomputed only B's credits. The system under test is the 512-row, 303-question, 13-model GPQA evaluation in the attached draft. We compare observations in this finite table. The original score file does not identify its exact machine or scoring procedure. All conclusions below are conditional on the particular observed measurements.

We fixed B and the two-thirds rule before the new grades. We scored all 4,329 distinct displayed prompt/response texts with a separate implementation of the public InternLM2 20B reward model. We used the checkpoint's user/assistant format plus a reward token in float16, then changed the arithmetic to bfloat16, or prefixed a short system message in float16. The order of the studies was specified in writing. The table below shows strict first probabilities in percent. Every column uses the same 12 other models. The original rule uses B's old scores for ordering the options. Refitting uses the measured B for that ordering. New grades never choose a new model.

| New measurement | Changed comparisons over all legal options, out of 47,750 | Frozen rows | Frozen questions | Refit rows | Refit questions |
|---|---:|---:|---:|---:|---:|
| Original grades | 0 | 65.01 | 51.63 | 65.01 | 51.63 |
| Float16 | 40 | 64.34 | 48.50 | 64.64 | 49.62 |
| Bfloat16 | 300 | 63.96 | 48.73 | 65.69 | 55.88 |
| Added system context | 3,534 | 27.98 | 12.62 | 66.63 | 65.39 |

## An implication for all maximizing distributions

The following extension arose after seeing the first frozen probabilities. Both sets of original margin optima at 1, 13, 26 and 52 decisions were fixed beforehand. The 52-decision test on the float16 and bfloat16 measurements was specified after float16 replay and before bfloat16 results. The exact range argument is exploratory.

In float16 just four *distinct* ordered comparisons flipped. Each shift cost B one credit on a subset of options of a different question. There were no offsetting gains. Only one of the 2,560 displayed comparisons on the released file changed. For every distribution maximizing B's old strict-first probability on whole questions, B wins on a set $H$ of probability $p=6625399/8240400$ (80.4014%). The binding-rival argument in the previous response forces its lead over A on $H$ to be exactly one. Elsewhere it loses to A by at least 217. It can lose a strict win on replay by losing one credit. It cannot gain one.

One question has twelve options. Their B-minus-A gaps are zero on four, one on six and two on two. The changed comparison occurs on four of the ones and both twos. On this question, $p>8/12$ requires that all positive-gap options enter $H$ with their full reference mass, for every optimum. It follows that at least $6/12$ of the overall mass must lose a win. Thus the new win probability is at most $p-1/2=30.4014\%$.

**We claim the full range after rescore is exactly $[0,p-1/2]$.** Use the original optimal conditional marginals on $H$ with proportional cutoff ties. The four loss events on this branch have *unconditional* masses $1/2$, $13876951/74163600$, $6808519/41202000$, and $p/3$. Their sum exceeds $p$. Within $H$ nest the events for the upper endpoint, or wrap them end-to-end on a circle of circumference $p$ to cover the branch for the lower endpoint. Conditional on each loss indicator, sample the corresponding question option from its conditional distribution. This constructs a joint law on these four units for each endpoint.

The key issue is compatibility with *all* other constraints. Treat the four units together as a single unit with that exact joint law on the successful branch. Its mean vector is the sum of the four conditional means. Its coordinate widths are at most the sums of the four widths. Using these upper bounds, the previous sufficient reserve criterion holds for either joint law. The new reserve has 16 unaffected units, capacity 7.033769 against width 7, and minimum slack 0.739307 on the other contrasts. The construction therefore preserves the full joint distribution on the four units and meets every constraint. Use the residual reference probabilities on each question on the complement. Mixtures interpolate. This range describes variation over the *set* of old maximizers. Its endpoints use knowledge of which four comparisons changed. Only the upper bound applies directly to a previously fixed but otherwise arbitrary maximizer.

Every original 13-decision optimizer retains **exactly 75.97%** strict wins under the same perturbation. No draw loses more than four credits and the complement stays below A. Under bfloat16, losing at most 20 credits implies every 26-decision optimizer retains its strict wins. The low-branch check also rules out any new strict wins, giving exactly **71.21%**. A 52-decision optimizer gives a lead of at least 26 with probability 61.41% on both. The system context can cost up to 167, leaving that comparison unresolved.

## Questions

1. Does every step in the exact range argument follow? Scrutinize especially the distinction between conditional and unconditional masses, proportional versus arbitrary ties, and whether the reserve construction can preserve an entire four-unit law.
2. Do you see a flaw in the two verification paths or their linkage to the new measurements? What can be independently checked without the local raw data? Which falsification test would you require?
3. Should the transfer result be central, a short robustness demonstration, or supplementary? Give your most skeptical assessment of its meaning. Identify any unjustified inference or issue that would prevent a strong submission, and advise on which results to drop to fit eight pages. Limit the answer to two or three substantive recommendations beyond checking correctness.
