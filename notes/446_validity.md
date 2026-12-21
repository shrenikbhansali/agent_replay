# Does avoiding invalid programs explain the advantage?

[Mechanism](445_overlap.md) · [Checks](../src/check446.py) · [All results](../results/skills/validity446) · [Job 7811564](../logs/ed-check446-7811564.log)

The planner can check whether a program executes or a graph conforms to the local constraints, before the outcome. It may therefore benefit from pairing versions even if their only difference is validity. To measure where a change in validity could account for the improvement, take all four assignments of the learned versions to the two blocks of calls for the same task and training draws. Compare the two opposite assignments with the two identical assignments. Break the difference down over nested subsets.

* **Always possible** means every assignment produces at least one locally valid answer. The agent could submit something under all four assignments.
* **Both blocks** means every block under either training recipe has a valid answer.
* **All valid** means each of the six underlying outputs passes local checks.

These subsets are fixed across the four assignments, defined with hindsight about alternative executions. They do not depend on the truth. We average differences times the subset indicator over **the whole experiment**, retaining the original denominators. Thus a contribution of one point on a half-sized subset implies a two point average change among that subset. Compare within a procedure, as different procedures have different subsets.

### Repeated retrieval

| Task | Size | Δ submitted total | From always possible | From both blocks | All valid share | Δ reach from all valid | Δ submitted from all valid |
|---|---|---:|---:|---:|---:|---:|---|
| [SQL](../results/skills/validity446/sql1/all.csv) | 1B | +1.61 | +0.33 | +0.28 | 22.2% | +0.33 | +0.25 [0.08, 0.46] |
| [SQL](../results/skills/validity446/sql7/all.csv) | 7B | +2.33 | +1.25 | +0.97 | 55.5% | +1.44 | +0.72 [0.30, 1.20] |
| [SQL](../results/skills/validity446/sql13/all.csv) | 13B | +0.72 | +0.38 | +0.36 | 66.1% | +0.67 | +0.39 [0.12, 0.69] |
| [Tools](../results/skills/validity446/tool1/all.csv) | 1B | +6.50 | +1.24 | +0.39 | 12.6% | +0.33 | +0.12 [−0.01, 0.26] |
| [Tools](../results/skills/validity446/tool7/all.csv) | 7B | +2.64 | +0.58 | +0.34 | 42.3% | +0.49 | +0.29 [0.06, 0.52] |

On the 7B SQL task, over half the total improvement comes from requests with at least one valid answer under every assignment. There is an improvement in coverage even when every candidate is valid, about 1.44 points of the total 3.33. In the smaller tool planner much of the advantage is concentrated where an assignment can leave the agent without a valid answer. The evidence for a change in submitted accuracy with all outputs valid there is inconclusive. This decomposition cannot identify the effect of an intervention such as a grammar-constrained decoder. Such a decoder could change which programs a model actually produces.
