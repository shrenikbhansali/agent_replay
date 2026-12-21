# When does a household agent stop needing examples?

20 December 2026, 22:35 UTC · [Design](751_pre.md) · [Interactive evaluation](../src/release754.py) · [Analysis](../src/assess756.py) · [Means](../results/program/756/olmo7/123/means.csv) · [Paired intervals](../results/program/756/olmo7/123/effects.csv) · [Transitions](../results/program/756/olmo7/123/transitions.csv) · [All orders](../results/program/756/olmo7/123/byorder.csv)

The agent installs a new procedure and updates two memories before changing its weights. One memory stores supported calls and the other guides navigation. It makes **one high-level call**. A shared controller executes the call for up to 50 simulator commands. We measure game success. “Without examples” omits three demonstrations from the language model's context. The updated library, visible names and execution memory remain in place.

## The new skill catches up without displayed examples

The primary 7B learner (VX) practices each record once without examples and once with them. We use three projections of published behavior orders, six procedures, 84 training-source development games per skill, 55 rooms and 504 distinct games. The 15 release boundaries give 1,260 assessments of incoming procedures and 3,780 of earlier ones. These are repeated observations of the same games. Per-order and per-release means receive equal weight. Intervals resample the same rooms jointly across conditions 10,000 times, conditional on the learned policies.

| Game success (%) | Before, no examples | Before, examples | After, no examples | After, examples | Reduction in retrieval benefit (points) |
|---|---:|---:|---:|---:|---:|
| Incoming | 36.19 | 58.57 | 68.17 | 68.02 | +22.54 [19.17, 25.98] |
| Earlier | 65.28 | 73.78 | 72.23 | 75.65 | +5.08 [3.48, 6.81] |
| Incoming, unseen goal triple | 36.17 | 57.95 | 63.06 | 63.18 | +21.66 |
| Earlier, unseen goal triple | 57.69 | 65.53 | 64.20 | 67.49 | +4.54 |

The first two changes differ by **17.46 points [13.40, 21.56]**. The corresponding per-order differences are 22.94, 14.22 and 15.22 points. Direct access to the new skill improves even when the exact procedure, object and destination triple has not appeared together in any supported teaching call available at that release. That subset contains 581 incoming assessments and 1,801 earlier assessments of 237 games. It need not contain new objects, rooms or procedures. Differences between subsets are descriptive.

On the full incoming panel the procedure itself is correct in 71.27% of cases without examples before practice and 96.19% afterward. With examples it increases from 81.35% to 95.87%. Game success with help also increases, so the falling advantage of examples is not explained by worse assisted performance. The intervention includes all supervised practice, replay and associated weight changes. To attribute this to examples during learning one must independently manipulate which examples are paired with which requests while practicing.

### What happened to individual games?

| Incoming before practice | Neither after | No examples only | Examples only | Both | Initial count |
|---|---:|---:|---:|---:|---:|
| Neither | 251 | 33 | 22 | 174 | 480 |
| No examples only | 14 | 9 | 0 | 19 | 42 |
| Examples only | 15 | 7 | 21 | 281 | 324 |
| Both | 55 | 19 | 23 | 317 | 414 |

Of 324 incoming assessments that initially succeed only with examples, 281 subsequently work both ways. For unseen triples this is 93 of 122. The reverse transition also occurs. A previously soluble game can become impossible for both policies. These counts are selected by initial outcomes and cannot establish what would have happened without a weight update.

## Operational consequence

The self-check compares the learner's responses to its retained demonstrations, hiding each demonstration when grading it. It estimates which procedure is needed from the nearest archived request. A separate age policy uses that same estimate to show examples only for newly installed procedures before practice.

| Practice and deployment | All available games before (%) | After (%) | Mean model tokens before / after |
|---|---:|---:|---:|
| Direct specialist (VM) | 59.00 | 75.23 | 447 / 447 |
| Retrieval specialist (VL) | **71.19** | 75.20 | 519 / 519 |
| Mixed, no examples | 55.90 | 71.13 | 447 / 447 |
| Mixed, examples | 68.60 | 73.07 | 519 / 519 |
| Mixed, age rule | 63.69 | 71.13 | 469 / 447 |
| Mixed, self-check | 68.30 | 73.35 | 769 / 748 |
| Copy top archived call | 19.33 | 19.33 | 0 / 0 |

Before practice the self-check beats the age rule by 4.61 points [3.34, 6.13] and falls 2.89 points [1.50, 4.35] short of VL. After practice it trails VM by 1.88 [1.02, 2.79]. It switches on 47.87% of games. Its use of demonstrations falls from 55.27% to 26.63%. Yet keeping the old choices reaches 73.49% after practice. Global checks reach 68.31% and 73.33%. At the observed volume the checks cost about 282 model tokens per game and do not pay for themselves.

The self-check succeeds within 15 commands on 54.31% of games before practice and 58.71% afterward. Mean lengths are 12.13 and 11.64 commands with 0.09 invalid commands per game both times. The retrieval specialist achieves 56.75% and 60.02% within 15 at 12.03 and 11.50 commands, respectively. The token estimate covers the initial model call including its output and an amortized share of the check. Simulator execution, memory ranking and weight updates are separate costs. The full [table](../results/program/756/olmo7/123/means.csv) includes every prespecified comparator and cost.

## Repeatability

We matched the original post-practice queries for all incoming releases and the last full assessment. The model input token count and goal agree for all 15,120 overlapping comparisons, of which 15,033 have the identical generated call. A total of 38 game outcomes differ after regeneration with different inference batches. See [order 1](../results/program/755/olmo7/1/overlap.csv), [order 2](../results/program/755/olmo7/2/overlap.csv) and [order 3](../results/program/755/olmo7/3/overlap.csv). Equal calls lead to equal simulator outcomes. The small difference between the two post-practice specialists is within the scale of variation from these comparisons. Earlier development results informed this study, which uses a shared bounded executor. Neither the private training reserve nor any official evaluation games enter the analysis.
