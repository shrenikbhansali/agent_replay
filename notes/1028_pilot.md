# When the stale example demonstrates the requested operation

[Design](1028_pre.md) · [two histories](../results/program/1028/two.json) · CPU 7882679. Development follow-up to [996](996_pre.md). Every row in the primary comparison is one of the **399** cases with exactly one example of the target method. Make that example stale and leave the other current, or leave it current and make the other stale. All calls must get the full method and argument object correct. Average each condition over both orders of the same demonstrations on the same dialogue turn.

| Model update | Target example stale | Other stale | Target minus other |
|---|---:|---:|---:|
| Recorded T | 49.75 | 68.80 | −19.05 |
| Independent I | 58.21 | 68.17 | −9.96 |
| I minus T | +8.46 | −0.63 | +9.09 |

The difference of differences is +9.09 [6.42, 11.83] conditional on the fits, +10.40 for OLMo 3 7B and +7.77 for Granite 8B. For method alone it is +8.58, for a valid call +12.03, after supplied translation of names +1.88. This is much more specific than a uniform increase in accuracy. The relevant example can differ in content beyond the method name. The intervention changes the language of *all* fields in that example.

The first four GPU jobs exited on an undefined CAP before generation. The original worker is kept, the replacement [worker](../src/pair1028b.py) was checked on CPU before fitting, and the results use the four corrected evaluations only. See [timeline](../CAMPAIGN_2.md).
