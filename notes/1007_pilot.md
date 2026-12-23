# A valid search can return the wrong trains

22 December 2026, 14:08 UTC. [Design](1007_pre.md) · [fixed lookup contract](1007_contract.md) · [table sources](../external/cx_lookup/manifest.json) · [support](../results/program/1007/support.json), CPU 7881072 · [paired train](../results/program/1007/a.json), CPU 7881088 · [unmodified](../results/program/1007/natural.json), CPU 7881089. OLMo 3 7B and Granite 3.3 8B, same first history as [1002](1002_pilot.md). Exploratory regrading of already generated calls.

The [MultiWOZ train table](https://raw.githubusercontent.com/budzianowski/multiwoz/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/db/train_db.json) has 2,828 rows and 2,462 distinct train IDs. Compare row sets exactly. We used an offline search with strict arrival and departure comparisons, validated by independent parameterized lookup of every gold query. The table has at least one matching train in **both** worlds of 154/160 travel cases in A, with disjoint results across a swapped origin and destination. In 85 of 154 the previous query returns the same results in both respective worlds. This can happen when the only change is a booking detail. Report the remaining 69 separately. There are no nonempty-query wins from returning the empty set. These are custom search criteria, distinct from corpus-level dialogue success.

| On 154 train cases with both searches defined | Correct search on all four | Search plus booking | Exact state | 69 with changed search | After supplied name repair | Fully translated prior |
|---|---:|---:|---:|---:|---:|---:|
| 16-row Match | 0.32 | 0.16 | 0.16 | 0.72 | 59.90 | 75.32 |
| 16-row Cross | 53.25 | 50.00 | 47.89 | 56.88 | 58.12 | 71.43 |
| One-row Match | 0.00 | 0.00 | 0.00 | 0.00 | 50.81 | 68.18 |
| One-row Cross | 48.86 | 45.78 | 43.18 | 48.55 | 52.44 | 68.67 |

Evaluate the two test orders and two role assignments within each migration direction and require all four results to match. Average over both directions and learners. The one-row difference is +48.86 [44.16, 53.41] points. Counting all six unsupported train cases as failures gives levels of 47.03 and 0.00. Full prior translation assumes the correspondence, yielding C.

**The cost of fewer rejections matters.** Of individual paired train predictions under one-row Match, 99.76% are rejected, 0.24% return the right result set. With one-row Cross, 13.56% are rejected, 5.15% are empty, **18.87% return nonempty wrong results**, and 62.42% succeed. These are rates over issued actions, so they differ from the stricter all-four outcome. Calling a wrong result a successful lookup because validation passes would badly overstate the improvement. A system in which an invalid call is cheap but a wrong train is costly should consider the latter error separately.

The unaltered set has 96/100 linked train, 90/100 restaurant, 84/100 hotel and 92/100 attraction cases. Taxi has no comparable table. On the **362** supported turns the one-row intervention changes correct result sets from 1.80% to 64.36%, a difference of +62.57 [59.05, 65.88]. The Cross level is 58.25% when counting all 38 unsupported cases as failures. Requiring booking values as well gives 61.19% on the linked set. On the 238 where a successful search needs a change, the rate is 62.92%. On the 16-row version the corresponding linked result-set levels are 1.66% and 70.37%. The known-map baseline and the single-turn limitation remain. No live travel or payment action was attempted.

## Four agents

[Same strict 154-train panel](../results/program/1007/four.json), CPU 7881282. Adding OLMo 2 7B and Phi-4, the one-row rates for a correct result in all four queries average 47.97% for Cross versus 0.08% Match. On individual actions Cross incurs 18.55% nonempty wrong results compared to 0.14% with Match. Validity and usefulness are different outcomes. On [362 supported unaltered turns](../results/program/1007/fourfull.json) CPU 7881540, a correct result rises from 3.59 to 64.78% and a nonempty wrong result from 0.41 to 10.50%. With one issued call in each direction, a policy that abstains when uncertain has a meaningful opportunity to reduce wrong results.
