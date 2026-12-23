# SQL transfer has a useful failure boundary

22 December 2026, 12:49 UTC. [Design](971_pre.md) · [inventory](970_design.md) · [three-model report](../results/program/971/three.json), CPU 7880297. On 192 held queries from 24 training databases, exact returned answer in percent, equally weighting OLMo 3 7B, Granite 8B and OLMo 2 7B. Each had one first history. The database bootstrap retains all probes and model outputs together. Neither the official database evaluation sets nor the development B allocation are included.

| Acquisition | Old with examples | New codes alone | New codes with old examples | Reused codes alone | Reused codes with old examples | Reused with converted examples | Reused plus retry |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cold | 22.05 | 28.82 | 18.23 | 29.69 | 21.70 | 22.57 | 33.51 |
| Stable | 44.10 | 40.62 | 34.72 | 44.27 | 42.88 | 44.27 | 47.57 |
| Vary | 45.14 | 44.97 | 36.46 | 46.53 | 44.97 | 46.53 | 48.44 |

A reused code is an opaque column identifier reassigned to a different column of compatible type. The selected reference queries include 157 cases where the original statement would return the wrong answer silently and would fail if those codes were retired. This intervention is strong on the references. It has a much smaller effect on the learned agent. We classify a wrong answer as an identifiable silent historical error when that exact generated statement also gives the right answer on the old store.

With Stable, old demonstrations on reused names change answer success by **−1.39** points [−4.86, 2.26] and identifiable silent errors by **+0.87** [−0.35, 2.78]. Their level is just 1.04%, 1.27% in the affected subset. Under Vary, the corresponding changes are −1.56 [−4.34, 1.39] and +0.69 [0, 1.91]. The comparison offers little direct evidence for a large silent-error effect. Many executed errors do not have a correct old-world interpretation.

When codes are retired, the same examples increase Stable's invalid-query rate from 26.74% to 41.84% and cut exact answer by 5.90 points [−10.59, −1.56]. Trying the no-example prompt after invalid execution yields 43.92%, slightly above the no-example policy. Vary still loses 8.51 points without this fallback. Cold also loses 10.59 on retirement and 7.99 on reuse. One can obtain a large acquisition benefit and still see a transfer cost when using obsolete demonstrations. The evidence gives **no reason to claim** that the acquisition here created the general problem.

**Decision.** Keep the execution result as a scope check. [977](977_pre.md) instead asks how a previously generated SQL draft affects an edited question. The agent's own history could have a different effect from unrelated demonstrations. Leave panel B and the remaining conversational queries alone unless a stronger prospectively specified test is justified.
