# Do memory records supply decisions left open by a learned rule?

20 December 2026 · [Design](543_pre.md) · [Implementation](../src/case543.py). Job 7847110 used five goal folds, reconstructing the earlier procedure and verifying every query's five retrieved episode IDs were from other folds. All rows refer to the prior successful demonstrations on which that procedure abstains. The same source episode cannot vote twice. Each action is scored by its share of transferable selector votes within each of the five neighbors. A neighbor with no compatible mapping contributes zero.

| Domain and reference | Actions | Raw command, correct / proposed | Transfer only | Transfer + raw | Fixed records, transfer + raw | Transfer + raw at 0.80 |
|---|---:|---:|---:|---:|---:|---:|
| [Home](../results/program/543/home/summary.csv) | 592 | 134 / 524 | 173 / 538 | 163 / 574 | 40 / 545 | 14 / 25 |
| [Grid](../results/program/543/grid/summary.csv) | 716 | 421 / 656 | 479 / 716 | 494 / 716 | 194 / 716 | 231 / 271 |
| [Shop](../results/program/543/shop/summary.csv) | 153 | 0 / 3 | 104 / 153 | 104 / 153 | 96 / 153 | 53 / 61 |

Memory can vote even when a previous identifier is absent. The fixed set of unrelated records does surprisingly well for shopping, where most proposal power could come from the supplied lexical selectors. Literal copying almost never supplies a product. At 0.80 on the grid raw commands reproduce 226 of 252 actions, against 231 of 271 for the combination. A high vote does poorly on household decisions, where many locations can be valid starting points. These measurements establish reproduction on earlier states only. A live comparison must charge all retrieval, use the trained model on abstentions, and separate a useful mapping from useful retrieval.
