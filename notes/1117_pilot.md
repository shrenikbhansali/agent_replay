# What the next agent brings back

[Protocol](1117_pre.md) · [generation and verification](../src/next1117.py) · [audit](../src/report1117.py). Development follow-up to [1106](1106_pilot.md). Each student becomes a collector on 128 separate map edits after the first intervention. Every edit has only one populated interpretation. All four combinations per edit are attempted with the earlier model frozen. The approval predicate checks parsed parameters and actual rendering including the requested display.

## First three collectors

[7893599](../results/program/1117/three.json). Granite 8B, Phi-4, OLMo 2 13B. Percent of 256 attempts per student and relation or 128 questions per student, averaged equally.

| First history | Agreement approvals | Conflict approvals | Opposite region on conflict | All four approved | Valid |
|---|---:|---:|---:|---:|---:|
| Agree | 99.87 | 47.40 | 46.74 | 36.20 | 97.92 |
| One | 99.74 | 78.91 | 2.21 | 66.41 | 92.97 |
| Coin | 100.00 | 99.09 | 0.26 | 98.44 | 99.80 |

One changes just the earlier prompts of two answers among 498. The increase in next-wave conflict approvals is **31.51 [28.13, 34.90] points** for this trio. Individual differences +55.47, 0, +39.06. Coin raises the same rate by 51.69 [48.70, 54.69] points relative to Agree. This is new collection, with no attempt at adapting to the 128 questions before each answer. On these particular questions all errors at the exactly opposite location should yield empty maps. Distinguish this measure of location from the false nonempty images on the separate 200 evaluation pairs.

The downstream approval masks have 319, 498 and 314 entries under Agree and 460, 498 and 414 under One. For Granite the log gains 145 calls and loses 4. For OLMo 2 13B gains are 111 and losses 11. For Phi-4 even the 498 raw answers coincide. After deterministic serialization each log writes the canonical successful responses, permitting an internal check. On Phi-4 a weight-matched comparison of the two logs should have zero effect. [Crossing all logs with weights](1118_pre.md) will show how much remains after a further update.

## All seven

[7893808](../results/program/1117/seven.json). A, O and C denote Agree, One and Coin. Counts include all approvals under either relation among the 512 trials per learner.

| Learner | A conflict % | O conflict % | C conflict % | A count | O count | C count | Gains and losses, O vs A |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 3.52 | 83.20 | 98.83 | 265 | 469 | 509 | +205 −1 |
| Granite 8B | 25.00 | 80.47 | 98.83 | 319 | 460 | 509 | +145 −4 |
| OLMo 2 7B | 0.78 | 4.69 | 96.88 | 255 | 262 | 497 | +10 −3 |
| OLMo 2 13B | 22.66 | 61.72 | 98.44 | 314 | 414 | 508 | +111 −11 |
| Phi-4 | 94.53 | 94.53 | 100 | 498 | 498 | 512 | +0 −0 |
| Mistral Small 24B | 88.67 | 98.83 | 100 | 483 | 509 | 512 | +28 −2 |
| OLMo 3.1 32B | 98.05 | 99.22 | 99.22 | 507 | 510 | 510 | +4 −1 |

Across all seven, the mean conflict approval rate increases from 47.60 to 74.67%, **+27.06 [25.17, 28.96] points**, positive for six of seven and over ten points for four. This meets the criterion. Among the agreements the change is −0.22 points from 99.78%. The fraction approved on all four rises from 40.74 to 66.07%. Overall validity declines from 98.49 to 96.34%. The foregone failures do not all become correct calls. Coin increases conflict approvals by 51.28 [49.22, 53.29] points over Agree to 98.88%. A remaining question is whether subsequent training makes up for the differences, especially with the >85% approval rates already seen on three of the seven collectors.

