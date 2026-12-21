# The updated weights carry most of the observed improvement

20 December 2026 · [Protocol](565_pre.md) · [Deployment interface](558_pre.md) · [Endpoint interventions](../src/cube565.py) · [Cell means](../results/program/565/olmo7/I/cube/cells.csv) · [Paired contrasts](../results/program/565/olmo7/I/cube/contrasts.csv) · [Per request](../results/program/565/olmo7/I/cube/individual.csv) · [Verification](../results/program/565/olmo7/I/cube/verified.json). CPU analysis 7848275. This is the secondary mechanism study on the original 7B interleaved supervised panel. The [longitudinal result](564_results.md) takes priority.

We replayed the same 528 requests with each of the eight combinations of the initial and final weights W, executable list H and episodic memory M for each learner. The learner starts with an existing adapter, nonempty memory and list. Thus a zero effect of **updating** a component says little about a system that has never had that component. The teacher history and memory at each time are the same in both learners.

| Change from initial components to final components | Uniform U, points [95% interval] | Joint G, points [95% interval] |
|---|---:|---:|
| All three | +5.62 [3.05, 8.29] | +5.46 [2.31, 8.44] |
| W alone | +5.46 [2.64, 8.24] | +4.37 [0.74, 7.73] |
| H alone | −0.18 [−2.74, 2.34] | −0.97 [−3.67, 1.67] |
| M alone | +0.26 [−1.32, 1.73] | +0.26 [−1.32, 1.73] |
| W when H and M already updated | +5.32 [2.38, 8.25] | +5.56 [2.29, 8.58] |
| H when W and M already updated | −0.20 [−2.40, 2.03] | +0.20 [−2.24, 2.70] |
| M when W and H already updated | +1.55 [−0.45, 3.55] | +0.75 [−0.97, 2.51] |
| All three minus the sum of isolated changes | +0.08 [−3.17, 3.32] | +1.81 [−2.28, 5.93] |
| Three-way interaction | +0.97 [−1.26, 3.19] | −0.75 [−3.17, 1.62] |

The Shapley decomposition averages marginal gains over all six installation orders. For U the estimated contributions are +5.22 W, −0.35 H, +0.74 M. For G they are +5.09 W, −0.26 H, +0.63 M. Values are rounded. Shapley values divide the change in these deployments. They cannot tell us the counterfactual result of retraining the model on data from a different policy.

The initial agent uses 5.77 calls per request and 6.43 case lookups, with 0.66 actions chosen by memory. U at the endpoint uses 4.43 calls and 7.96 lookups, with 3.15 actions chosen by memory. G uses 4.82 calls and 7.49 lookups, with 2.83 actions chosen by memory. The count of delegated decisions rises substantially even where the measured marginal value of refreshing the store is low.

## Where changes matter

Each entry is the number of newly solved games followed by the number lost. For one-component comparisons both other parts are at their final versions. The comparison changes only the named component. No row or column should be summed to estimate an independent sample size.

| Learner | Environment | All | W | H | M |
|---|---|---:|---:|---:|---:|
| U | ALFWorld | 16 / 3 | 20 / 3 | 4 / 4 | 4 / 2 |
| G | ALFWorld | 17 / 6 | 20 / 5 | 5 / 5 | 3 / 1 |
| U | BabyAI | 17 / 9 | 9 / 6 | 7 / 8 | 6 / 1 |
| G | BabyAI | 16 / 6 | 14 / 7 | 5 / 4 | 1 / 0 |
| U | WebShop | 17 / 14 | 0 / 0 | 15 / 15 | 11 / 11 |
| G | WebShop | 17 / 14 | 0 / 0 | 16 / 16 | 11 / 11 |

In WebShop both weight replacements left every full-success indicator unchanged at the endpoint with updated external support. Yet changing the external list altered 30 or 32 outcomes, exactly balanced in both cases. Current evidence does not favor keeping a procedure with the particular model used to train it. Matching the final U and G lists with their respective adapters scored −0.40 points versus exchanging them [−1.09, +0.20]. Nominal intervals use the original grouping by room, seed and query group, conditional on one archive and learner draw. The separate disabling interventions remain useful because early external support could already solve a task.

These are insights about acquired skills and how an agent uses them. They do not yet show that a new coordination algorithm improves the full system.

## Which external baseline is strong enough?

The [expanded panel](../results/program/565/olmo7/I/extended/contrasts.csv) holds the model update fixed. Each difference is full system minus comparator in success points at 7B, equal weight on the three environments, with paired nominal 95% intervals.

| Comparator | Uniform U | Error-prioritized G |
|---|---:|---:|
| Plain actor | +2.54 [−0.30, 5.50] | +4.09 [1.10, 7.36] |
| Suppress episodic reads in place | +7.54 [4.32, 10.76] | +9.05 [5.56, 12.69] |
| Recompile without episodic reads | −0.40 [−2.46, 1.72] | +0.28 [−1.79, 2.51] |
| Compile assuming an always-wrong actor | +2.54 [0.29, 4.86] | +1.98 [−0.39, 4.24] |
| Select by episode precision with retrieval fallback | +0.83 [−1.65, 3.14] | +0.60 [−1.80, 3.13] |

Removing a component from an already trained system can be much more expensive than designing the system without it in the first place. In ALFWorld the G contrast falls from 16.67 points to 1.67 after recompilation. In BabyAI it falls from 2.98 to 0.00. In WebShop it falls from 7.50 to −0.83. Include the separately built control when evaluating changes to any channel. These development experiments use the same underlying tasks and one stream, with restricted action choices in some environments.
