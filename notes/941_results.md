# 941 · Old examples can override the new menu

22 December 2026. Pilot using seed 93801 at five models on the same 162 APIGen development calls as [937](937_results.md). [Protocol](941_pre.md) · [corrected evidence](../results/program/941b/pilot.json) · [prefix regrade](../src/refix941.py).

**Direction change.** The preliminary cost of uniform replay on a universal version prefix in 937 does not generalize cleanly to one update in balanced histories. U − T under a partial change averages +0.62 pp [−2.81, +4.02] with opposing signs across models. **Adding old retrieval is the larger problem**, even after conditioning on an unchanged trained model. A simple schema check repairs most of these isolated one-field changes. Move to human-written revisions before investing in a training remedy.

## Free generation

One plausible alias replaces a single field on eight of the 32 listed tools at a time. O updates eight distractors. M changes the target tool and seven others. J gives an explicit map in addition to the M list. E takes M and supplies the two original examples retrieved under the old schema. W keeps the original typed menu and explicitly tells the agent to follow its current field names. V prefixes every field with v2_ under the W instruction.

| Exact calls, equal model weights (%) | B, no update | T, recorded successes | U, uniform replay |
|---|---:|---:|---:|
| O, target stays the same | 83.2 | 83.8 | 84.0 |
| M, one field changes | 63.0 | 73.7 | 74.3 |
| J, M plus a changelog | 52.3 | 63.8 | 68.3 |
| E, M plus old retrieval | 13.1 | 14.0 | 12.3 |
| W, original names | 83.3 | 84.0 | 84.3 |
| V, every field renamed | 11.7 | 16.7 | 15.2 |

The U − T difference changes by +0.49 pp [−3.08, +3.97] from O to M. With the tool name fixed, the same contrast changes by −0.49 pp [−4.38, +3.04]. For W to V it changes by −1.85 pp [−5.19, +1.57] in free generation. Both interventions and histories differ from the original two-wave observation. All intervals are paired percentile intervals from 10,000 draws of the 31 represented tools at the fixed fitted weights. The five models share tool and request identities. No seed generalization is inferred.

| M, free (%) | B | T | U | U − T in pp |
|---|---:|---:|---:|---:|
| Olmo 3 7B | 43.2 | 69.1 | 79.6 | +10.49 |
| OLMo 2 7B | 51.2 | 58.6 | 67.9 | +9.26 |
| OLMo 2 13B | 61.7 | 73.5 | 73.5 | 0.00 |
| Granite 3.3 8B | 75.9 | 86.4 | 82.1 | −4.32 |
| Zephyr 7B | 82.7 | 80.9 | 68.5 | −12.35 |

## Stale retrieval and a cheap baseline

E − M under U is −61.98 pp [−71.93, −50.94]. On the 135 calls that retrieve the target, it is −75.56 pp [−82.34, −67.90]. On the other 27 it is +5.93 pp [0.91, 11.18]. Target retrieval is observed and not randomly assigned. These groups can differ in difficulty. Adding retrieval changes context length too. A matched prompt with identical retrieved requests and updated outputs is a necessary control.

Under U on E, 77.90% of all generated responses name the correct tool and use at least one obsolete key. **71.60% exactly reproduce the old target**. Replacing one unknown key with the unique missing declared key brings the score from 12.3% to 84.1%. A known-map translator reaches 84.0%. With no retrieved examples the same automatic rule reaches 84.3% on M. It can introduce erroneous repairs when the schema is optional or the call is otherwise wrong. About 6.0% of all E responses are modified for the gold method but remain wrong. The diagnostic does not measure downstream cost of accepting such a call. The result establishes an avoidable conflict on a controlled schema change. A method for the paper must beat cheap output validation, stale-example filtering, fresh examples, and no examples on more substantive changes.

## Correction and reproducibility

Use **941b** in all reports. The first 941 script checked token IDs at the prefix boundary but decoded the newly generated piece in isolation. On Zephyr, SentencePiece dropped a space between the supplied method and its argument object. That made all forced-tool answers fail the parser on that model. The GPU tokens were intact. CPU job 7878639 decoded the original complete contexts with continuations, checked all 4,860 gold continuations, and preserved the original results for comparison. It changed 436 Otool and 390 Mtool exact indicators, all on Zephyr. All six free-generation conditions and other models’ exact scores were unchanged. Of 4,557 free outputs with the correct method, 4,515 matched the forced response text after stripping outer whitespace. The remaining differences are generation sensitivity, so treat the fixed-tool probe as a separate decoding condition.

The original 7878621 report under `941/pilot.json` is superseded. CPU job 7878654 regenerated the report via [probe941b.py](../src/probe941b.py). The source programs and the old and new summaries remain separately pinned.

