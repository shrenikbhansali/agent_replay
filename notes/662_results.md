# The first three public behavior orders can be projected onto the same text-game population

20 December 2026 • [Plan](662_pre.md) · [Source comparison](654_results.md) · [Crosswalk](../src/project662.py) · [Verified counts](../results/program/662/verified.json) · [New sequence study](663_pre.md)

The source lists five orders and reports three seeds. Our initial three-order projection uses the first three because their trajectories share an internal ordering. References to three orders in the sealed plans mean the selected subset.

All 816 enrolled ALFWorld training games match ALFRED training trajectory IDs across orders 1–3 in Appendix B.2. All 2,537 path and instruction-index pairs match by ID and index range. This does not prove identical text across releases. The existing 120 probe games remain outside training. For the other 696 trajectories the 2,163 indexed instructions give an unusually clean test of **arrival order and repeated feedback**. The same 116 trajectory IDs per family occur in the same internal order across all three streams. The movable receptacle family drops out. The episodes use the ALFWorld text interface and native actions. These are derived streams and cannot be compared with the original visual scores as if the inputs and actions were identical.

| Order | Six remaining task types in order | Repeated trajectory from a prior batch | Further descriptions in the trajectory's first batch | Prior batch after within-type shuffle |
|---|---|---:|---:|---:|
| 1 | Lamp, heat, place two, cool, place, clean | 153 | 1,314 | 1,419 |
| 2 | Place, place two, clean, heat, lamp, cool | 144 | 1,323 | 1,419 |
| 3 | Place, lamp, clean, place two, cool, heat | 145 | 1,322 | 1,418 |

In each row, exactly 696 first observations plus the next two columns sum to 2,163. A 16-row current batch includes its last incomplete group here. The same shuffle seed is applied within each family independently of its position. Order 1 therefore moves from 7.1% to 65.6% of incoming rows referring to a trajectory in a previous batch, with identical actions, wording inventory and family order. This measures the availability of earlier feedback, with no assumption that a model would use it. The first-description-only control has zero repeated trajectories.

[Study 663](../src/reissue663.py) enforces 32 intake trials and 84 disjoint development trials per family. It reserves index 2 as an unseen instruction index on intake trials. Across 192 incoming trials, 191 have an accepted demonstration and 188 admit the action-derived translation. Nine index-2 requests have a normalized match in the eligible first two descriptions within their own group. Among the other 504 requests, 21 have a similar match. These are string matches, independent of which descriptions a given policy is allowed to use. The exact [enrollment output](../results/program/663/helper.json) also records each learned procedure's support. Rechecking the JSON pair type fixed a stopped curator assertion before any bundle was exported. The corrected run is 7850864.
