# The missing information is recoverable. The models do not recover it.

[Design](1084_pre.md) · [graphs](../src/graph1084.py) · [training](../src/clients1084.py) · [verification note](1084_check.md) · [audit](../src/report1084.py) · [first two agents](../results/program/1084/first.json) 7887996 · [expanded comparison](../results/program/1084/cover.json) 7888171. Earlier [one-model check](../results/program/1084/opening.json) 7887876 and [coverage check](../results/program/1084/coverone.json) 7888110 use the same observations.

**Constructed binary convention problem.** Both possible installations generate the same visible questions. A client can use the original or reversed channel order. In Separate, flipping all four bits in the other component changes the correct answer on every common probe, with no change to training. All possible bit assignments are enumerated. Four are consistent. Link exchanges two edges out of eight. Only two assignments remain, and they differ by a global flip that never changes a handoff. The four probe edges are still absent. Cover also includes the complementary edges on half of the verified answers and so directly demonstrates every tested handoff.

| Credited graph | Model probe accuracy | All eight | Model on the eight Link edges | Solving the graph and retaining the model's edit |
|---|---:|---:|---:|---:|
| Separate | 49.88 | 0 | 51.55 | 50 |
| Link | 50.53 | 0 | 51.33 | 100 |
| Cover | 50.41 | 0 | 50.31 | 100 |

OLMo 3 7B and Granite 8B, 333 and 452 previous approved suffixes, 100 new pairs of colors, equal weight over paired installations and models. Every probe response is legal and the requested new size is correct. **The primary prediction fails** with zero groups solved under either Separate or Link. Individual success rises 0.66 [0.09, 1.19] points. The simple rule using only the learned relative bits, the two allowed channel conventions and the agent's new size improves by 50 points.

There is no evidence here of a failure specific to composing a path. Link fails even on handoffs it saw under positive weight, and explicit Cover is equally poor. Treat the experiment as a boundary of this training procedure with arbitrary client names. The elementary identification result says what the log permits within a known hypothesis class. It makes no guarantee about this optimizer finding the rule.
