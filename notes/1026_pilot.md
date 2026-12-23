# What a cheap search check can and cannot catch

[Plan](1026_pre.md) · [seven models](../results/program/1026/sevenv2.json) CPU 7881982 · [one row, four models](../results/program/1026/four.json) CPU 7882027 · [unmodified turns](../results/program/1026/natural.json) CPU 7882028. Initial CPU job 7881972 failed to parse the historical call supplied in the prompt. It had used an output parser expecting generation metadata. Reading that input directly as method and JSON fixed the failure. The action parser is unchanged. The decisions do not inspect any query result.

## A previous vocabulary on 154 supported train episodes

Seven [998](998_pilot.md) Cross learners. These are individual searches averaged within episode. Incorrect means a nonempty wrong return. Withheld includes invalid proposals. Remaining mass up to 100 is empty returns. Precision conditions on a nonempty return. The last column values a correct lookup at 1 and an incorrect one at −3, then scales per 100 attempts. Withholding everything scores zero. This ratio of costs is illustrative.

| Action check | Correct | Incorrect | Withheld | Precision | Utility |
|---|---:|---:|---:|---:|---:|
| Direct | 67.82 | 19.45 | 7.34 | 77.72 | 9.49 |
| Ground | 58.02 | 14.18 | 24.20 | 80.36 | 15.48 |
| Keep | 65.55 | 13.88 | 15.69 | 82.53 | 23.91 |
| Both value tests | 56.18 | 10.00 | 30.48 | 84.90 | 26.19 |
| Reverse two fields and check | 62.08 | 14.52 | 20.41 | 81.05 | 18.53 |
| Reverse and both value tests | 52.09 | 7.61 | 38.22 | 87.26 | 29.27 |
| Same-agent registration and route | 35.05 | 5.18 | 3.11 | 87.12 | 19.50 |
| Agreement with that route | 28.28 | 2.42 | 68.74 | 92.11 | 21.01 |
| Agreement on values alone | 58.31 | 10.89 | 28.79 | 84.27 | 25.65 |
| Shared registration and route | 79.08 | 14.08 | 3.11 | 84.89 | 36.85 |
| Agreement with shared route | 56.39 | 4.95 | 37.60 | 91.93 | 41.54 |

Ground requires novel values to occur literally in the current dialogue. Keep requires all earlier values, ignoring the spelling of keys. Their combination suppresses 9.45 points [6.91, 12.21] of wrong results at a cost of 11.64 correct. Of the direct errors, 3.94 points repeat the previous result. On 69 journeys requiring a change the combined check reduces wrong results from 21.69 to 14.00 and correct results from 65.81 to 60.56. The order check needs another model call. Agreement with the shared registration needs two calls plus an existing reusable correspondence. Its reduction of incorrect results is 14.50 [12.70, 16.38] over Direct.

## Transfer of the policy

With one presentation per success in the first four agents, Direct has 59.01 correct to 18.55 incorrect. Combined literal checks give 49.23 and 10.33, shared agreement gives 46.49 and 4.32. **The trade changes on unmodified episodes.** On the 362 linked unmodified turns across four services, Direct gives 64.78 and 10.50. Combined value checks give 44.92 and 6.63. Their utility at the stated costs is 25.03, down from 33.29. Shared agreement gives 44.92 and 2.76, for 36.64. Shared routing alone gives 75.45 and 10.81, or 43.02. At ten units per wrong result the respective values for Direct, both checks, shared agreement and shared routing are −40.19, −21.37, +17.30 and −32.63. A deployment conclusion depends on the costs of silence, false positives and an available map. These are pinned offline result sets, without a user model, dynamic database or completed purchase.
