# Many successful calls but little room to adjust a three-way selection effect

Development. [Protocol](1056_pre.md) · [Generation](../src/select1056.py) · [Analysis](../src/report1056.py) · [Two learners](../results/program/1056/two.json) CPU 7884757.

The initial agents propose 5,864 calls each, eight for each of 733 practice requests, under two list versions, two example versions and two requests for which source to follow. On 478 requests in 284 conversations the examples show every needed field of the required method. The remaining 255 do not enter the primary comparison. This is a controlled client instruction and a deliberately generous interaction budget.

| Covered requests | OLMo 3 7B | Granite 8B |
|---|---:|---:|
| Approvals out of 3,824 | 1,992 | 1,999 |
| Success when versions agree | 76.67% | 65.85% |
| Success when versions conflict | 27.51% | 38.70% |
| Both instructions right, per conflict orientation | 1.36% | 0.00% |
| Both instructions right allowing either complete version | 46.03% | 74.90% |
| Only list half complete | 27 | 4 |
| Only example half complete | 41 | 1 |
| Both halves complete | 0 | 0 |
| Neither complete | 410 | 473 |
| Signed share of approval mass, List minus Example | −0.60 pp | −0.25 pp |
| Approved mass on a unique complete half | 13.65% | 1.00% |
| Weight moved to eliminate the feasible signed component | 3.16% | 0.25% |

Both studies show substantial association between list and example versions among approvals. A much smaller part of the selected distribution can be changed while **also** preserving every pair of input margins with the requested authority. Signed selection largely cancels. When a request lacks a complete half, its table is fixed under the pair constraints and nonnegative mass. The [1057](1057_pre.md) prespecified direction based on the difference in numbers of movable questions is negative on OLMo 3 (27−41) and positive on Granite (4−1). Granite has only five movable questions. Its Only comparison is therefore a feasibility check. The sign need not equal the raw signed mass across all approvals, which also includes unchangeable cases.

These counts limit the generality of a deliberately constructed three-factor shortcut in [1055](1055_pre.md). The stronger empirical association in these rollouts is the simple two-source agreement effect.
