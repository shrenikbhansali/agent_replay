# 1173 · When advice and the next search command diverge

[Plan](1173_pre.md) · [Source](../src/pairs1173.py) · [Counts and pairs](../results/program/1173/7925400/checked.json) · [Model comparison](1175_pre.md)

CPU job 7925400 rebuilt 1,776 action presentations from each teacher, always the same 222 successful games. Each row uses a different complete path. Columns count the number of sampled search decisions on which the named helper would recommend the exact next destination. All three helpers have access to the opening observation and prior actions and observations. None observes the target object's hidden location.

| Teacher | Search presentations | Distinct search states | Empirical memory | Authored order | Hash order |
|---|---:|---:|---:|---:|---:|
| Empirical memory | 688 | 614 | 670 | 321 | 68 |
| Authored order | 707 | 631 | 314 | 692 | 104 |
| Hash order | 838 | 812 | 157 | 145 | 810 |

The same helper matches nearly all decisions by its own teacher and can be much less predictive of another teacher. Agreement is a property of the helper and the specific trajectory together. It does not establish that a destination contains the object.

For the empirical teacher there are 192 permissible pairings in which the same item is being sought in two games and the two different recommended locations can legally be exchanged. A disjoint maximum-weight matching found 58 pairs covering 116 distinct states, 124 presentations and 88 games. All changed destinations are visible, available and unvisited in the other state. The complete multiset of suggestion strings, labels and display positions is preserved. The assignments can therefore test sensitivity to plausible conflicting recommendations without changing their overall frequency. This intervention deliberately breaks some agreements and is a diagnostic. The separate [1174 design](1174_pre.md) uses unchanged suggestions throughout.
