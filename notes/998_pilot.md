# Keeping the values while changing their role names

22 December 2026, 13:39 UTC. Development evidence from the first release order on OLMo 3 7B and Granite 3.3 8B. [Selection](981_pre.md) · [acquisition](991_pre.md) · [mechanical names](992_pre.md) · [generated synonyms](997_pre.md) · [order experiment](998_pre.md) · [checked results](../results/program/998/two.json), CPU 7880812 · [initial baselines](../results/program/992/basics.json), CPU 7880726.

## Can an agent use a previous state without adopting obsolete names?

Take 200 MultiWOZ training conversations (160 train, 40 taxi). A recorded user changes search constraints while both previous locations remain unspoken. Supply the previous correct state and the last system and user utterances. Ask for an updated state in the format of a tool call. Exchange the two locations in a counterfactual copy, and write the two keys in both orders within each copy. The primary score requires **all four** edited states exactly right. Dropping the state or treating the first location as the departure cannot pass. Strings may be among the source's accepted alternatives. Each direction of a constructed vocabulary change is scored separately, then averaged before bootstrapping whole conversations. The prompt offers five services.

In five releases each agent learned to state search constraints under the original contract. Of 744 subsequent attempts, 440 and 487 were correct. These are distinct conversations from the 368 teaching and all evaluation conversations. Neither teaching nor rehearsal has the two hidden location roles together with both values unspoken in a selected edit. Practice still offers experience with multiple slots, including 344 and 383 successes carrying any two unchanged roles. This is a specific compositional test.

Render a second vocabulary from the published historical field names and descriptions using the original instruction model once per slot. Require a common prefix on these generated names. Before adding the prefix, two of 30 synonyms per model coincide with a test alias. One such collision is train departure for OLMo, neither of Granite's involves a location role. The evaluation alternative is a study-authored paraphrase dictionary. These are constructed service revisions on real dialogue turns.

Cross both vocabulary choices and both key orders for previous and target objects. In each learner's update present all 16 training rows together. Give credit to eight whose **languages agree** (Match), or to the other eight (Cross). The target always follows the menu. Every ordering of previous and target roles gets the same total credit in both treatments (Free). The models see identical physical input and target IDs, row order, successful records, schedule, and weighted marginal exposures. Each verified record has unit total mass.

| Outcome, average % | Match | Cross | Difference in points [95% interval] |
|---|---:|---:|---:|
| X, both roles and both orders, **entire update exact** | 1.50 | 47.13 | +45.63 [41.25, 50.00] |
| X, original previous names to revised menu | 3.00 | 44.50 | +41.50 [36.50, 46.75] |
| X, revised previous names to original menu | 0.00 | 49.75 | +49.75 [44.00, 55.25] |
| X, all eight including both directions | 0.00 | 26.75 | +26.75 [22.00, 31.50] |
| X, both locations under required keys and method | 2.13 | 91.50 | +89.38 [87.00, 91.75] |
| X, both locations anywhere in parsed output | 99.25 | 98.63 | −0.63 [−1.63, 0.25] |
| X, entire update after known translation | 53.00 | 50.00 | −3.00 [−6.63, 0.63] |
| C, previous and current vocabulary agree | 65.75 | 62.00 | −3.75 [−6.13, −1.50] |

Each row except all eight requires the four versions for each direction. Intervals condition on the two trained agents and fixed tasks. X gains are +48.50 for OLMo and +42.75 for Granite. They are +46.72 over the 160 train conversations and +41.25 on the 40 taxi conversations. A simple input-level accounting shows previous-vocabulary keys on 94.53% of all X responses under Match and 4.75% under Cross. Valid outputs increase from 4.78% to 93.09%.

## Practical and scientific limits

* **Translation wins when available.** The full-output translation row uses the known correspondence and rejects unknown or duplicate aliases. Current role correctness alone allows wrong or additional fields. Translating the state **before** invoking the agent can instead recover the C condition, competitive even on the stronger all-four score. A result here concerns direct use of the current interface, not an advantage over an agent with a registry map.
* **The comparison measures deployment behavior.** A location value appearing somewhere says little about a complete task. There is no execution server. Real previous states are supplied, keeping error propagation out of this test. Taxi and train cases were selected on two values retained. The [Natural](999_pre.md) evaluation checks unmodified changes across all five domains.
* **Do not attribute the entire gain to randomized order.** Under independent [992](../results/program/992/basics.json) mechanical names and ordinary order the Cross variant gains just 9.25 over Agreement. The dictionaries, ordering and physical costs all differ from 998. Sorted, Linked, Opposite and Affix controls identify what contributes. No model so far proves genuine invariance under all permutations.
* **Compute.** The experiment gives 16 physical rows and 8 positive rows per success. Real training plus preparation took about six and eight minutes on the two Cross jobs. A convincing method should also work when ordinary rehearsal would spend just one presentation. [1002](1002_pre.md) and [1003](1003_pre.md) address that question.

## Seven systems across 7–32B

CPU 7881630–32 and 7881650. [Full matched table](../results/program/998/seven.json) for OLMo 3 7B, Granite 8B, OLMo 2 7B, Phi-4 14B, OLMo 2 13B, Mistral Small 24B and OLMo 3.1 32B from one history each. Each direction requires both previous states and both orderings correct. X goes from 2.75 to 52.96, **+50.21 [46.25, 54.14]**. In model order +48.50, +42.75, +26.75, +55.50, +37.00, +73.00 and +68.00. Matching languages fall from 68.71 to 65.96. When the evaluator translates recognized keys and methods using the known mapping, X goes from 50.07 to 55.50, +5.43 [3.18, 7.79]. This smaller contrast varies substantially by model. Translating the prior first recovers C.

[Direct role accounting](../results/program/1020/seven.json) checks just the two relevant keys in either spelling, without checking method and other fields. Both roles correct rises from 86.61 to 94.04, +7.43 [5.86, 9.00]. Both correct with **active spelling** rises from 10.68 to 93.50, +82.82. Actually reversing the two locations is rare at the individual action level, 0.36 versus 0.58. Finding both locations anywhere in all four versions is near ceiling, 99.50 versus 98.93. Most of this effect is about issuing the current names reliably when carrying over values. It does not show that learners were generally confused about which destination was which.

[Registration comparison](../results/program/1004/seven.json) gives 36.68 versus 36.29 when the same agent builds the prior translation and 27.14 versus 55.14 on its symmetric output repair. A stronger shared model can make a much better dictionary. [Query comparison](../results/program/1007/seven.json) on the smaller 154 cases gives all-four correct returns 2.92 versus 60.20. At individual queries, nonempty wrong returns rise from 0.96 to 19.45. Prior translation gives 77.37 versus 73.84 all-four. Never select a model solely by number of accepted queries. These are development estimates over the same conversations.
