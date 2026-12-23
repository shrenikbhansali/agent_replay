# What changes if the collector is the same?

[Plan](1106_pre.md) · [assignments and evidence](../src/single1106.py) · [reconstruction](../src/report1106.py) · [double-checked approval tables](../results/program/1106/locked.json) 7891363 and [earlier execution](../results/program/1106/proof.json) 7891361. Development. The two CPU executions agree in every number and input hash. The first validation attempt, 7891340, used the alternate extraction script introduced to handle numeric spelling in the 32B answers, causing a mismatch against earlier script digests. We re-ran the original extraction code for the Mistral, OLMo 2 7B and 13B logs before the first GPU submit. The remaining four histories use their checked masks, strings and hashes. The worker checks every positive-weight pair, including raw string equality.

## Retrospective single-collector interpretation

**Mistral Small 24B can provide both sets of approved examples.** Take the conflicts and agreements selected by OLMo 2 7B on matched requests in [1095 and 1096](1094_pilot.md). Mistral tried all of them. It submitted exactly the same answer on each. It also submitted exactly those answers for its own selection. In particular no response needs to be copied onto an unverified prompt. Rebuilding the histories using the Mistral trials alone gives the exact token and weight sequence of each original fit, on each model.

| One Mistral log | Two agreeing approvals preferred | Mistral's original coin with fallback |
|---|---:|---:|
| [Maps, three learners](../results/program/1106/sameG.json), 7891445 | | |
| Crossed pairs per 249 edits | 0 | 103 |
| Return opposite area on conflicts | 49.12% | 0.08% |
| Succeed on eight | 27.00% | 96.00% |
| Succeed on sixteen | 18.33% | 90.17% |
| [Dialogue, three learners](../results/program/1106/sameD.json), 7891446 | **Imitate OLMo 2 7B** | |
| Crossed pairs per 164 turns | 3 | 53 |
| Use examples' method vocabulary on conflict | 38.86% | 1.42% |
| Submit the correct call | 26.89% | 60.37% |
| Correct if translated | 67.81% | 61.74% |

On maps the agreement-first rule exactly recovers the OLMo 2 log. On dialogue copying its selected prompts still uses the choices of the other collector, and three requests differ from the agreement-first policy. The rule can also reproduce every literal example selected by OLMo 3 7B, Granite or Phi-4 on dialogue. The reverse relation is asymmetric. For example OLMo 2 7B could not supply all of Mistral's selected calls.

These results identify **two valid interpretations of exactly the same comparison**. With an identical retention rule, switching collectors leads to a different selection because of the rejected trials. With the collector fixed, the two choices of approved prompts alone suffice. The second description is a retrospective support check. It would be incorrect to count two replications. The common requests originally relied on all seven teachers. Training on the full log is a separate comparison [1099](1099_pilot.md).

## The only forced disagreement on maps

One training question differs, a request to resize a map from 192 by 96 to 96 by 256 pixels for area [−62, 6, −60, 8]. It happens to be the fourth question in step 18 of 63. The question was selected by the one discrepancy between the teachers' feasible choices for the agreeing policy. Mistral supplied both accepted prompt pairs. [Granite](../results/program/1106/granite.json) 7891583, [first three](../results/program/1106/three.json) 7891646. Crediting only two different prompts out of 498 drives copying on conflicts from 49.12% down to 3.42%, **−45.71 [−47.71, −43.67]**. Granite and OLMo 2 13B decline by 61 and 76.75 points respectively. Phi-4 starts at 4.25% and rises by 0.625. Correct images on conflicts go up 34.25, fewer than the eliminated copies. Validity falls 4.44 points overall. Getting all eight goes from 27.00 to 53.33%, +26.33 [22.67, 30.00]. All sixteen goes from 18.33 to 38.17%, with a decline of 11.50 points on Phi-4. The Mistral coin history with 103 such exchanges scores 96.00 and 90.17% on those two measures.

[Two more](../results/program/1106/early2.json) 7891661. On OLMo 3 7B, copying falls 94.50 and all eight rises 32 points. On OLMo 2 7B the decrease is just 4.375 and neither succeeds on all eight. Both additional baselines initially give zero for all eight. Report attempt 7891543 preceded these two baselines and stopped without an aggregate. These are different subsets of the one planned seven-model comparison. [1107](1107_pre.md) tests sensitivity to the identity of the sole changed question, including exact repeats and a census.

## One collector on dialogue, choosing without the second teacher

[Three learners](../results/program/1106/dthree.json) 7891778. Restrict to the 164 shared dialogue requests. For every key both the agreement-first and common-coin policy use Mistral's own successful responses in their original prompts, with 328 identical responses per history. One uses agreements throughout and the other crosses in 53 of the 164 requests. The latter is the original Mistral condition. The former no longer needs the OLMo selections. All three models show substantial changes.

| Measure on 730 turns | Agree | Coin | Coin minus Agree, pp |
|---|---:|---:|---:|
| Method from other registry on conflict | 43.24 | 1.42 | −41.83 [−44.68, −39.01] |
| Correct on conflict | 24.02 | 60.37 | +36.35 [33.29, 39.47] |
| Correct after known translation | 67.99 | 61.74 | −6.26 [−8.30, −4.24] |
| Schema-legal error on conflict | 8.68 | 26.30 | +17.63 |
| Correct on agreement | 71.28 | 69.45 | −1.83 |
| Original direct | 48.08 | 41.96 | −6.12 |
| Simultaneously correct on all three | 13.29 | 29.13 | +15.84 [13.50, 18.31] |

Individual declines in using the other vocabulary were 42.19, 35.34 and 47.95 points. The change is larger than half the earlier contrast. The values above are recomputed per turn before rounding. The intervals are paired by dialogue (320 groups) for a fixed set of learners. Removing the last three conversions from the imitation log increases other-registry use 4.38 [3.51, 5.30] but changes translated success by just 0.18 [−0.50, 0.87].

This reverses an apparent recommendation. If success means an exact first response to a conflict, coin is far better. If the caller has an exact translator between the two schemas and uses it, the learner trained on agreements is more useful. With no translation and an extra penalty for schema-legal errors the break-even point for these two policies on conflicts is approximately 2.06 exact successes per such error. This calculation holds error severity constant and assumes schema-violating mistakes are free, neither measured in a live service.

## Seven-learner comparison of the one exceptional map

[Primary](../results/program/1106/primary.json), 7891828. All seven use the original order and one training history. The following percentages are means over the same 200 evaluation pairs. The last columns require all 8 or 16 relevant WMS requests for that pair to return exactly the reference image. Only agreement and One are shown.

| Learner | Copy on conflicts, agree → One | All eight, agree → One | All sixteen, agree → One |
|---|---:|---:|---:|
| OLMo 3 7B | 97.13 → 2.63 | 0 → 32 | 0 → 4.5 |
| Granite 8B | 66 → 5 | 7.5 → 52 | 6.5 → 44.5 |
| OLMo 2 7B | 82.75 → 78.38 | 0 → 0 | 0 → 0 |
| OLMo 2 13B | 77.13 → 0.38 | 0 → 37 | 0 → 33 |
| Phi-4 | 4.25 → 4.88 | 73.5 → 71 | 48.5 → 37 |
| Mistral Small 24B | 22.13 → 1.13 | 28.5 → 89.5 | 24.5 → 87 |
| OLMo 3.1 32B | 1.13 → 0.13 | 91 → 96.5 | 89.5 → 95.5 |
| Equal mean | 50.07 → 13.21 | 28.64 → 54.00 | 24.14 → 43.07 |

Changing two of the 498 prompts reduces copying by **36.86 [35.79, 37.93] points**. Four learners improve by over ten points. On one learner copying increases and two improve by under five. All eight improves by **25.36 [23.00, 27.71]**, with five improvements, one tie and one loss. Success on individual conflicts rises 29.57 [28.32, 30.86] points. Individual agreements change by −0.04 [−0.18, 0.09]. Overall syntax validity falls 2.32 [1.94, 2.72] and on OLMo 2 13B falls 11.81. The threshold is exceeded on both planned outcomes. Intervals condition on this one intervention in this one position. Mistral is both the collector and one of the seven learners.

These histories are purposefully organized around agreements. Mixing hundreds of calls in an ordinary log is a different training distribution. [The new census](1107_pre.md) asks how typical this single intervention is. [An influence test](1108_pre.md) asks which requests matter given the position.

## What if we change many of those pairs?

[Seven with Coin](../results/program/1106/seven.json) 7891882. Choosing the hash-preferred successful pair at each question changes 103 of 249 choices. All seven students receive the very same 498 approved answers and exposure counts under all three policies.

| Which prompts are retained | Conflict copy | Wrong map on conflict | Conflict correct | Agreement correct | All eight | All sixteen |
|---|---:|---:|---:|---:|---:|---:|
| Agree | 50.07 | 50.00 | 45.23 | 99.79 | 28.64 | 24.14 |
| One | 13.21 | 13.11 | 74.80 | 99.75 | 54.00 | 43.07 |
| Coin | 0.04 | 0.04 | 98.88 | 99.52 | 97.29 | 91.29 |

Wrong map means exact agreement with the other region's complete reference image, including the edit. Copy checks the old coordinates even if another parameter is wrong. Coin minus Agree on all eight is **+68.64 [66.93, 70.36]** points, positive for all seven students. The price on agreements is 0.27 [0.02, 0.55]. The Coin comparison is the same as the [two-collector contrast](../results/program/1095/sevenpair.json) 7891881. The same-collector reading can dispense with teacher identity in every selected trial, given the common set of practice questions. There is no claim that a serving system collecting a single trial per interaction can obtain any desired combination freshly scored by the same collector.

[Prefer every available conversion, first three map learners](../results/program/1106/maxG.json) 7892411. On 229 converted pairs and 20 agreements the learners produce the right image for all eight in 99.00%, all sixteen in 90.33%, and are correct in 99.54% of conflicts. Coin scores 96.00 and 90.17 on the joint metrics. Both choices make old coordinate copying very rare, with 0.08 points difference.

## Full paired endpoints

[All seven, 7892851](../results/program/1106/maxGseven.json). The conversion-first map history (229 pairs, 20 forced agreements) reaches 99.45% correct on conflicts, 98.79% on agreements, 97.00% on all eight and 88.14% on all sixteen. The extra conversions improve individual conflict accuracy by 0.57 [0.21, 0.95] points over Coin. They lose 0.29 [−0.79, 1.29] on all eight, and **3.14 [2.00, 4.29]** on all sixteen. OLMo 2 7B accounts for almost all of the latter loss, scoring 22.5 points below Coin.

[The original dialogue contrast on seven](../results/program/1106/sameDseven.json), 7892494, identical in training to [1096](../results/program/1096/sevenpair.json), 7892479. Imitating OLMo 2 7B means keeping three conflicting pairs. Coin keeps 53. Both use the Mistral trials. Coin decreases the use of the examples' method names from 38.77 to 2.64%, and increases success on conflicts from 26.71 to 58.08% (+31.37 [29.02, 33.76]). Every learner benefits on first-call exactness. Coin also increases legal errors on conflict from 9.35 to 25.34% and decreases accuracy after a known translation from 65.23 to 60.59% (−4.64 [−6.27, −2.98]). Two of seven have a positive translated effect.

[Three learners under agreement-first and conversion-first](../results/program/1106/maxD.json), 7892521. Replacing the three conflicting pairs of the imitated OLMo 2 log with agreements takes the first-call score under conflict from 26.89 to 24.02%, and the translated score from 67.81 to 67.99%. The conversion-first choice yields 59.32 vs 60.37% first responses and 61.78 vs 61.74% translated, compared with Coin. These are also the three available histories under the [likelihood rules](1111_pilot.md) on this panel.

## Seven students on dialogue, using only the Mistral log

[7893478](../results/program/1106/dseven.json). The agreement-first and coin policies use the exact same 328 answers. Below, each number is the mean of seven students in percent, computed per turn. The conditional 95% intervals resample the 320 evaluation dialogues together for the seven fits. The signed changes use the unrounded cell estimates.

| Outcome | Agree | Coin | Coin minus Agree |
|---|---:|---:|---:|
| Other vocabulary on conflicts | 42.11 | 2.64 | −39.47 [−41.87, −37.15] |
| Correct on conflicts | 23.72 | 58.08 | +34.36 [31.89, 36.90] |
| Schema-legal error on conflicts | 7.96 | 25.34 | +17.38 [15.44, 19.35] |
| Correct after known translation | 65.42 | 60.59 | −4.83 [−6.51, −3.11] |
| Correct on agreements | 69.06 | 67.51 | −1.55 [−2.76, −0.37] |
| Original direct | 49.77 | 47.95 | −1.82 [−3.18, −0.47] |
| Correct in all three | 15.30 | 35.24 | +19.94 [18.00, 21.98] |

All seven improve by 31.23 to 41.37 points on the first conflict call. With the translator, only Mistral Small 24B (+3.01) and OLMo 3.1 32B (+0.82) improve. The break-even extra penalty on a legal error, assuming a utility of one per exact call and zero for other failures without translation, is 34.364 divided by 17.378, about 1.98. This tradeoff is specific to the two histories, conflict requests, and this utility. Coin also improves over the agreement-first policy on joint success. Conversion-first has 58.92% correct, 25.64% legal errors and 60.74% correct with translation on conflicts. The latter is still below Agree.

The same agreements can be selected without knowing which policy agrees, using [the incoming agent's likelihood](1111_pilot.md). Six of seven dialogue agents make exactly the same choice with that rule. The comparisons overlap.

