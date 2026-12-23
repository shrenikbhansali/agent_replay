# Approval without a curator

[Protocol](1139_pre.md) · [locked choices](../results/program/1139/locked.json) CPU 7896995 · [training](../src/plain1139.py) · [audit and scoring](../src/report1139.py). Uses the same two teachers and test calls as [1128](1128_pilot.md). Development. The controlled histories explicitly retained two presentations per question. This follow-up evaluates less restricted collection rules with unequal numbers of successes.

## All approvals on the three smaller students

[CPU 7897272](../results/program/1139/small3.json). Mistral's 1,744 approvals cover all 512 semantic combinations. OLMo 3.1 32B gives 1,912 approvals covering 509, including one successful call that was reserialized. On 1,611 prompts both succeed, 434 have different outcomes, and on three both fail. All successes receive unit credit. The two logs therefore differ in total mass, numbers of examples, wording frequencies and response counts. The physical training sequences are identical.

OLMo 3 7B, OLMo 2 7B and Granite 8B have respective balanced excesses of 13.38, 37.43 and 0.30 points in the rate of giving the opposite image after learning from the mistaken teacher. Mean **17.04 [16.01, 18.07]**, comprising 25.55 on Mistral's and 8.52 on OLMo's group. The direction agrees with the restricted log comparison, with substantial attenuation. Students trained from Mistral's vs OLMo's approvals get 93.23 vs 97.45% correct overall and 41.67 vs 68.50% on all 32. The exact test region contributes 2.15 of the 17.04 points after the presentation-and-edit shuffle, similar in magnitude to the original geographic comparison. Two further students are required for the primary comparison.

## Five students on all approvals

[CPU 7897623](../results/program/1139/full.json), primary Full policy with Phi-4 and OLMo 2 13B added. On the 1,157 calls where Mistral gave the opposite map and OLMo was correct the excess of giving the opposite map after learning from Mistral is **37.46 points [36.19, 38.78]**. On the 309 calls with the reverse pattern for teachers, the corresponding excess after learning from OLMo is 6.41 [5.10, 7.74]. The specified equal average of the two directions is **21.93 points [21.05, 22.83]**. This passes the five-point criterion and is positive for all five learners, ranging from 0.30 to 37.43. The two further individual results are 23.97 and 34.58.

| Successes from | Right image | Opposite | Valid | All 32 | Equal clients right | Changed clients right |
|---|---:|---:|---:|---:|---:|---:|
| Mistral Small | 91.40 | 7.74 | 99.48 | 25.70 | 84.56 | 98.24 |
| OLMo 3.1 | 97.71 | 1.02 | 99.26 | 74.30 | 98.91 | 96.50 |

A random reassignment of geography at fixed wording, edit, world and clients has expected excess 19.92, leaving 2.01 points specific to the individual location. Geographic matching is defined in [1136](1136_pilot.md). The complete success history gives a smaller contrast than the [paired policy](1128_pilot.md). Both the set of trials and the weighting changed between the protocols. Repeated attempts remain necessary for collecting Full.


## Try one wording of each question and keep every success

[CPU 7898539](../results/program/1139/once.json). Once is the same single attempt for both teachers, chosen by hashing the semantic question before fitting the students. This is a subsample of the full factorial collection. Each model learns only from its assigned teacher's approvals, with no pairing, deduplication, retry or access to the other's successes. Both attempts succeed on 392 of 512 questions, one teacher succeeds on 119, both fail on one. Mistral supplies 429 approvals and OLMo 474. All credited strings are literal, no reserialization. No empty batch required merging. Each student still performs 64 updates. The policy uses one attempt per client combination, four questions per geographic edit. [1142](1142_pre.md) is a separate experiment using just one attempt per **edit**.

On the Mistral-error stratum, training from Mistral's recorded successes raises the chance of giving the opposite image by 37.79 points [36.38, 39.20]. In the OLMo-error stratum the corresponding excess is 16.63 [14.11, 19.19]. The equal mean is **27.21 [25.64, 28.81]**. All five positive, 29.07, 49.52, 3.15, 34.73 and 19.59 in the original student order. The criterion passes. On those same sets of actual teacher mistakes, correct image rates decline by 28.56 points on average [26.85, 30.29]. On the broader groups specified by presentation alone, opposite-image excess is 26.98 [26.04, 27.91]. Shuffling the individual maps within their presentation and edit leaves 23.07 points in expectation. The 4.15-point residual is higher than on Full but still below five.

| Successes from | Right image | Opposite | Valid | All 32 | Equal clients right | Changed clients right |
|---|---:|---:|---:|---:|---:|---:|
| Mistral Small | 90.20 | 8.75 | 99.40 | 21.10 | 82.11 | 98.29 |
| OLMo 3.1 | 95.80 | 2.64 | 99.07 | 57.90 | 97.90 | 93.70 |

The two success streams differ in answer identities, approval rates and coverage. The common exposure to prompts within the computation controls the numerical setup, while credited examples can differ. This result is conditional on one attempt assignment and the same deliberately chosen teachers and questions. Repeated trials enabled the stored-table analysis. The training rule itself needs only the one attempt.
