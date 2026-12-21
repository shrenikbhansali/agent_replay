# The learned procedure covers different decisions across domains

20 December 2026. [Design](534_pre.md) · [Induction code](../src/induce534.py) · [Archive](531_results.md) · [Training intervention](535_pre.md).

For each of five folds we withhold all examples of a normalized instruction, learn a decision list on other approved games, then ask whether it would issue the archived action. A selector can use a public menu, an observed slot value or the ordering of observed choices. Guards test observable words, actions and state. The parsers, action grammar and candidate primitives were supplied in code. Fitting determines the guards, binding choices and order. Report exact teacher-command reproduction, which can underrate reasonable alternatives and overrate habitual mistakes.

| Domain | All decisions | Out-of-fold fires | Among these, exact | Coverage | Agreement given fire | Rules fit on all approvals |
|---|---:|---:|---:|---:|---:|---:|
| [ALFWorld](../results/program/534/home.json) | 1,172 | 580 | 553 | 49.5% | 95.3% | 17 |
| [BabyAI](../results/program/534/grid.json) | 768 | 52 | 48 | 6.8% | 92.3% | 4 |
| [WebShop](../results/program/534/shop.json) | 663 | 510 | 506 | 76.9% | 99.2% | 4 |

- Household location search yields zero exact predictions among eight proposals at 500 decisions. The other groups account for 272 matches among 288 proposals to access objects and 281 of 284 for interactions. The remaining decisions include information about where particular objects are likely to occur.
- Grid movement yields no matches among three proposals at 404 decisions. Object commands yield 48 among 49 at 364 decisions. Rules exclude little of the training distribution.
- Shopping yields 153 of 153 search commands, 200 of 204 options and 153 of 153 checkouts. It makes **no proposal on any of the 153 product choices**. The product title primitives could reproduce 141 of those choices with an oracle selecting among them. Choosing among candidate transformations is a different problem from having one available.

On all approved data the deployed lists cover 587, 58 and 510 states respectively with 577, 58 and 506 exact matches. Those are training fits and are excluded from the sample prioritization. The household selection can leave high-confidence errors uncovered by practice. Automatic execution can also reach states never seen on a demonstration. Evaluate the agent on new interactive games, including mandatory execution and off switches. The exercise is structured imitation with a human-designed DSL. It does not establish autonomous harness editing or a reliable learner.

