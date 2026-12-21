# Evidence in the original databases

20 December 2026. [Protocol](483_pre.md) · [history](480_pre.md) · [OLMo pilot](../results/program/483/olmo7/one/all.csv) · [by database](../results/program/483/olmo7/one/databases.csv). These are ordinary later questions and their original tables. The same 281 successful programs from the earlier D draw were available to every actor. Only the membership and presentation of the context change. No renamed fields.

## OLMo-2 7B, first draw

| Practice | None | Cross-database | Nearest three | Nearest one | Random local | Scrambled answers |
|---|---:|---:|---:|---:|---:|---:|
| D | 49.52 | 49.20 | 55.43 | 51.92 | 48.88 | 52.08 |
| M | 50.00 | 49.20 | 52.40 | 50.16 | 51.60 | 52.56 |

On 626 later requests in 28 training databases, the difference M minus D in the gain from using the closest local approvals versus none is **−3.51 pp** [−5.91, −0.91]. The corresponding effect of aligning the statements with the right supporting questions instead of cyclically misplacing them is −3.51 pp [−6.32, −0.99]. Correct programs versus mispaired examples share answers but the broken prompt is artificial. Relative to earlier retrieval from other databases the difference in gains is −3.04 [−7.09, +1.57]. The first-draw primary effect remains −3.16 [−5.30, −0.83] on [601 requests with a distinct simplified reference template](../results/program/483/olmo7/one/new.csv) and −4.59 [−8.31, −1.36] on [392 with low lexical similarity](../results/program/483/olmo7/one/low.csv).

The pilot supports additional paired draws. Its uncertainties condition on a single set of demonstrations from the same direct actor as one of the competing policies. Even a successful replication on the same questions would not resolve history selection or prove a general loss in ability. The nearest and random conditions also have different costs.

## Zephyr 7B pilot

[All 626 requests](../results/program/483/zd/one/all.csv) · [different templates](../results/program/483/zd/one/new.csv) · [low overlap](../results/program/483/zd/one/low.csv). D goes from 65.65% to 68.53% with closest local history. M goes from 62.30% to 67.57%. The M minus D difference in gains has the **opposite sign** from the OLMo pilot, +2.40 pp [−0.64, 5.18]. On different templates this is +2.66 [−0.57, 5.59], and on low overlap +3.06 [−0.63, 6.67]. Comparing correct versus cyclically misaligned answers instead gives −3.19 [−5.86, −0.64] across all questions. These contrasts measure different things. M has lower direct accuracy and derives a larger gain from including examples in this draw while depending less on the particular pairing. Future analyses should report the levels as well as changes. A general decrease in the practical value of local memory is unsupported by the two pilots.


## Three draws across both families

[OLMo](../results/program/483/olmo7/all/all.csv) · [Zephyr](../results/program/483/zd/all/all.csv) · [OLMo new templates](../results/program/483/olmo7/all/new.csv) · [Zephyr new templates](../results/program/483/zd/all/new.csv). Percent accuracy and point differences. N omits history. H shows closest earlier approvals. J has exactly the same set of questions and answers as H but rotates the answer assignment. Uncertainty conditions on the fixed history and three adapters per arm.

| Model | N | H | J | H − N | H − J |
|---|---:|---:|---:|---:|---:|
| OLMo D | 49.63 | 55.91 | 53.04 | 6.28 | 2.88 |
| OLMo M | 49.63 | 53.25 | 52.56 | 3.62 | 0.69 |
| Zephyr D | 65.28 | 68.05 | 64.96 | 2.77 | 3.09 |
| Zephyr M | 62.83 | 67.78 | 67.15 | 4.95 | 0.64 |

The primary M minus D effect on H minus N reverses across families. For OLMo it is −2.66 pp [−4.84, −0.29]. For Zephyr it is +2.18 [0.62, 3.84]. On new templates it is −2.55 [−4.70, −0.20] and +2.50 [0.85, 4.20]. Absolute performance with H is lower for M in OLMo (−2.66 [−4.69, −0.47]) and uncertain in Zephyr (−0.27 [−2.12, 1.52]).

The secondary H versus J contrast is −2.18 [−4.19, −0.26] and −2.45 [−4.22, −0.85]. On 601 new templates the point estimates both round to −2.05, with intervals [−4.22, 0.07] and [−3.84, −0.44]. The same sign across two models is informative. The deliberately corrupted examples are artificial, and greater robustness to them can be beneficial. It would take a natural decision with a genuinely ambiguous current request to attribute a loss in the ability to use the past. These are multiple development analyses on the same database clusters and one history. They should not be counted as independent confirmations.

