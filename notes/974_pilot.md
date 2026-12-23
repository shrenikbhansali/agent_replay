# The replayed answer stays the same. The lesson changes.

22 December 2026 at 12:45 UTC. First history on OLMo 3 7B and Granite 3.3 8B. [Design](974_pre.md) · [dictionary](973_pre.md) · [alias overlap](974_overlap.md) · [two dictionaries](../results/program/974/twolang.json) · [policies](../results/program/984/twov2.json) · [previous call](../results/program/975/two.json) · [MultiWOZ](../results/program/981/two.json). CPU 7880423, 7880410, 7880405, 7880417. The development requests recur across studies. Estimates average the two agents with equal weight and retain both models in every dialogue resample. Intervals do not quantify uncertainty across fits.

## Central observation

Agent histories supply one attempt per request, with both a menu and two retrieved examples. Of 733 requests, the two agents supplied 540 and 689 successful solutions, respectively. For each, two answer languages crossed with two ways of presenting the same examples produce four physical training rows. The menu always determines the correct answer language. When examples and menus agree, successful behavior is equally consistent with copying an example and following a signature. We can make these explanations diverge by assigning the exact same answer to the context in which those sources disagree. The physical rows, per-record marginals, optimizer schedule, total loss mass and positively weighted row count match. Both endpoints use twice as many positively weighted responses as a one-row rehearsal and four times as many physical rows. [976](976_pre.md) addresses practical cost.

Each cell below is exact complete call accuracy (%) on 730 requests in 320 dialogues. D and L retain the old interface without aids and with both aids. The remaining evaluations use two human-authored test revisions. F presents only the menu. C adds examples written in the current language, E presents the old examples, X presents examples in the other test language. Joint requires success under all six new displays, including v1 and a mixture of both test vocabularies. In Auto, v1 was never used in replay, and even X can contain incidental overlaps with the generated names.

| Training dictionary and credit | X | C | E | F | D | L | Joint | X after map |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Auto Agreement | 27.60 | 76.99 | 19.93 | 62.74 | 58.63 | 85.55 | 12.12 | 74.25 |
| Auto Conflict | 67.33 | 70.27 | 66.64 | 63.49 | 56.51 | 85.41 | 57.53 | 68.97 |
| Human Agreement | 31.23 | 74.73 | 21.99 | 63.49 | 65.14 | 85.00 | 16.10 | 72.95 |
| Human Conflict | 67.60 | 73.97 | 68.22 | 65.07 | 55.07 | 84.86 | 57.60 | 69.73 |

* **Auto** gives +39.73 points [36.51, 42.92] on X, and −6.71 [−9.08, −4.35] on C. The X minus C interaction is +46.44 [43.08, 49.66]. Old unaided D falls 2.12 points. On [349 items](../results/program/974/two.json) whose relevant new target and demonstration names avoid both practice vocabularies in both models, X gains 39.68 points. Auto requires only 80 name proposals per model, independent of the quantity of practice. The procedure uses a historical role map to re-render each verified success.
* **Human** reproduces X at +36.37 [33.52, 39.15], with C −0.75 [−2.53, 1.02] and D −10.07 [−12.37, −7.78]. The choice of alternate names matters. The difference between these two dictionaries also changes descriptions.
* **Why the impressive number deserves a smaller claim.** X outputs with a copied, out-of-registry method or a shown field absent from the target signature fall from 61.99% to 0.75% on Auto. The latter diagnostic uses the expected action and cannot be used to gate the agent. X validity rises from 31.92% to 89.04%. After recovering equivalents with the four-way map, X falls by 5.27 points [−8.01, −2.64]. This is evidence for a large change in which names the agent emits. It also identifies a meaningful loss of recoverable outputs.

## Deployment changes the comparison

In these particular revisions every demonstrated obsolete **method** is visibly absent from the menu. Removing both examples when that happens gives Agreement 62.74% in X. Conflict now wins by **4.59** points [2.19, 6.93]. On the two models separately this is +8.08 and +1.10. Keeping the examples initially and invoking a second, menu-only call on invalid output brings Agreement to 65.62%. The one-call Conflict advantage is then **1.71** [−0.56, 3.93]. With correspondence available, re-rendering both examples into C gives Agreement 76.99%, beating Conflict on X by 9.66 points. This oracle is attractive in practice when a registry supplies the mapping.

For a fixed mixture of X and C within every dialogue, the two raw Auto endpoints cross at 14.45% X [9.71%, 19.27%]. Against Agreement with the one-call filter, Conflict needs 59.39% X. Against the retrying baseline it needs 81.75%. These are sensitivity calculations. We have no evidence for these frequencies in production. A two-adapter router using only the menu can pick Agreement for C and Conflict for X. A single model approaching both merits a closer look.

## When discarding context is impossible

[975](975_pre.md) uses 100 follow-up pairs. Two possible earlier calls require different hidden values, and the new request must also change another field. Joint success is zero by construction for a deterministic menu-only agent. Conflict versus Agreement on X is **25% versus 21%**, a difference of +4 [−1.5, 9.5]. The individual effects are +11 and −3. On E0 with the actual historical vocabulary the difference is +9 [4, 14.5]. C falls 9 points. In the 195 unmodified follow-ups, X gains 5.64 [2.03, 9.39] but again one model loses. The gain on stale examples cannot establish selective memory use.

[981](981_pre.md) supplies an even tougher cross-dataset probe. A correct prediction must update the state while carrying both unspoken origin and destination correctly in two possible worlds and two key orders. In 200 MultiWOZ conversations and both migration directions, OLMo passes 0/400 on X with each rule, Granite passes 1/400 and 13/400. Pooled C drops from 28.25% to 18.88%. OLMo frequently uses a wrong grammar or mixed vocabulary. Granite parses many more calls but often emits old arguments. [985](985_pre.md) uses verified earlier calls during learning, with no MultiWOZ practice.

## Decision

Carry the matched causal effect forward. Keep the loss after translation, the visible-name filter and the cross-domain floor alongside it. A broad deployment claim would need to beat cheap baselines without sacrificing valid applications of past experience. The next decisions depend on independent histories, intermediate conflict probabilities, stronger parent baselines, [anchoring](979_pre.md) and [selective loss](982_pre.md).

## Five fitted agents

[Including OLMo 2 13B](../results/program/974/five.json), CPU 7881346, the five-model change is +45.73 [42.83, 48.62] on X, positive per agent (+40.00, +39.45, +37.26, +52.47, +59.45). E +51.32, C −4.38, D −4.93 and X after repair −4.08. [Cheap alternatives](../results/program/984/five.json), CPU 7881347. Direct X under Conflict is 65.15%, versus 19.42% under Agreement, 58.30% for Agreement with a filter and 60.79% with a retry. Under a perfect registry translation, server-side rewriting of the offered prior language gives 73.32% from Agreement.

On the 100 paired follow-ups where the earlier state is needed, [975](../results/program/975/five.json), CPU 7881522, gives +5.40 on X and −9.80 on C, with −5.00 after repairing X. Rehearsing retrieval is a weak answer to remembering useful parts of a specific interaction. Training through genuine consecutive edits in [985](985_pilot.md) remains important.
