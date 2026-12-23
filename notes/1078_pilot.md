# A small formatting intervention changes which errors execute

[Design](1078_pre.md) · [caller](../src/header1078.py) · [analysis](../src/report1078.py) · [seven agents](../results/program/1078/seven.json), 7887172. Development. The [interim report](../results/program/1078/opening.json) 7886925 covers five of the same agents.

## Practice coverage

The caller supplies the declared operation followed by a space, a left brace and an opening quotation mark after the assistant marker. Each untrained agent generates everything else through EOS. The first two columns report how many out of 1,024 requested edits produce a legal, bounded invocation without and with that prefix. Remaining columns refer to the prefixed runs only. Approval requires correct arguments and correct execution. Excess measures agreement of earlier and current conventions among approvals minus agreement among attempts, in percentage points.

| Model | Valid unaided | Valid with stem | Approved | Eligible pairs | Excess | Window excess | Swatch excess |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 867 | 967 | 602 | 134 | 35.68 | 46.21 | 27.21 |
| Granite 8B | 680 | 1,022 | 710 | 111 | 16.52 | 46.11 | −0.29 |
| OLMo 2 7B | 0 | 878 | 440 | 83 | 41.81 | 48.03 | 34.11 |
| OLMo 2 13B | 877 | 877 | 609 | 100 | 18.09 | 45.43 | 7.97 |
| Phi-4 14B | 0 | 1,024 | 733 | 96 | 7.02 | 23.33 | −0.18 |
| Mistral Small 24B | 0 | 1,024 | 711 | 67 | −4.53 | 15.61 | −29.47 |
| OLMo 3.1 32B | 1,024 | 1,024 | 833 | 136 | 11.66 | 30.37 | 0.00 |

All seven supply data for [1080](1080_pre.md), 4,638 successful responses. The prefix increases validity from 48.10 to 95.09%, +46.99 [46.47, 47.50] points, approvals from 33.47 to 64.70%, and **valid mistakes from 14.63 to 30.39%**. The first operation shows excess matching in all seven. On the second, Mistral Small succeeds 249 times in 250 conflicts and only 69 times in 262 agreeing settings. The agent can favor converting when copying is correct. An aggregate can hide which source combinations produce the failures.

## New requests, no training

| First wording | All eight | Single success | Valid error | Valid | Correct minus valid error |
|---|---:|---:|---:|---:|---:|
| Practice operations unaided | 9.14 | 33.40 | 15.66 | 49.06 | 17.74 |
| Practice operations with stem | 19.14 | 63.73 | 31.62 | 95.36 | 32.11 |
| Two other operations unaided | 0.07 | 17.44 | 16.79 | 34.23 | 0.64 |
| Two other operations with stem | 0.07 | 44.35 | 48.40 | 92.75 | −4.05 |

The same system and stock models, using new values for each operation. On the two other operations the supplied stem raises single execution success by 26.91 [26.19, 27.62] points while legal errors rise by 31.61 [30.93, 32.32]. The difference at equal cost is −4.70 [−6.01, −3.43]. When each invalid attempt has no cost, this caller loses utility for legal errors costing more than about 0.85 times a success. It gains utility on the two practice tasks at equal cost. Alternative documentation leaves all-eight at zero on the two other operations for both callers. Intervals resample 100 paired groups within each operation, conditional on the models and wording. The same cases also appear in [1072](1072_pilot.md).
