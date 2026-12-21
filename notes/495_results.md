# The dialogue data are new, the stores are familiar

20 December 2026. [Plan and attribution](495_pre.md) · [split](495_split.md) · [training files](../logs/get495a.log) · [catalog](../results/program/495/catalog.json) · [message projection](../logs/ed-project495-7844683.log). Both training files match the mirror revisions in the receipts. The two author repositories are pinned at [SParC](https://github.com/taoyds/sparc/tree/60d4a2706df31fb10ec4e36bb6da538fa31e1746) and [CoSQL](https://github.com/taoyds/cosql/tree/c356f772a2b2ffc386bacae21968320c50f7ffbf). The hub connector did not expose its search operation. The acquisition script used the public API and downloaded only the requested JSON files. The authors' sites offered archive-level links with a confirmation page. No byte comparison to those archives was possible in that check. The local source links are [SParC](../external/cl-data/dialog495/sparc.source.json) and [CoSQL](../external/cl-data/dialog495/cosql.source.json). All summaries here refer to the retained **training** dialogues, except for total source row counts.

| Statistic | SParC | CoSQL |
|---|---:|---:|
| Total entries in training file | 3,034 | 2,159 |
| Retained nonempty dialogues | 2,449 | 1,714 |
| Available turns | 7,276 | 5,844 |
| Follow-up turns | 4,827 | 4,130 |
| Follow-up also in Spider practice, normalized | 20 | 31 |
| Final goal also in Spider practice, normalized | 735 | 471 |
| Final goal also in Spider train, normalized | 2,396 | 1,714 |
| Follow-up occurrences sharing exact wording within a database | 385 | 22 |

Four SParC records without any messages cannot be served. Of 140 source databases, 29 were excluded from both dialogue analyses. All 111 remaining ones occur in both files. Some responses are genuinely underdetermined in isolation, including identical count requests in unrelated conversations on the same database. Identical wording need not imply different correct answers. The private grader must check that. The name of the final goal and all target SQL are unavailable to a policy.

The [CoSQL paper, §5.1](https://aclanthology.org/D19-1204.pdf) includes annotator clarifications in the state tracking input. The mirror has 572 retained turns containing vertical bars. An initial inspection found several in which the text includes a question, clarification and acceptance. Keep this text intact for the released task, report those cases separately and describe it as replay of conversational state tracking. The dialogue does not react to new model responses. We cannot infer active user-interaction skill from this replay. SParC decomposes an existing goal into a series of questions. Both corpora support a stronger test of the need for local context than stand-alone Spider. Neither provides a claim of clean generalization to an unrelated benchmark.

