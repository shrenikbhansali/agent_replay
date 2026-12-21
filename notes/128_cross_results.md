# All 18 matched contrasts share the sign

2026-12-15 19:02 UTC. The planned SmolLM2 1.7B and OLMo 2 7B checks pass the point criteria at each model × dataset mean. Every branch receives the entire original A training set again. New ordinary accuracy exceeds 92% throughout, old F remains high in all six model × dataset averages, new F falls in the presence of unrelated records on every seed and model relative to Blank and relative to before B. New R rises in every comparison. Across all 18 comparisons of Unrelated with Blank, the change in new F ranges from −82.1 to −13.2 points, and new R gains 8.5 to 43.5 points. Some individual seeds miss guard thresholds. Three seeds of a model share a corpus and models use the same split seeds. There are six distinct service splits on two datasets. Avoid a binomial test over 18 independent trials.

| Model | Task | A D/F/J after unrelated | B D before → after | B F before → after | B F blank → after | B R blank → after |
|---|---|---|---|---|---|---|
| OLMo 2 1B | CLINC | 94.7/90.3/81.8 | 34.2 → 96.1 | 82.8 → 48.3 | 79.2 → 48.3 | 80.1 → 94.4 |
| OLMo 2 1B | BANKING | 95.7/92.9/84.1 | 32.4 → 95.4 | 81.0 → 37.9 | 82.3 → 37.9 | 74.9 → 93.4 |
| SmolLM2 1.7B | CLINC | 93.6/88.2/73.7 | 33.8 → 94.8 | 78.2 → 53.6 | 81.2 → 53.6 | 69.1 → 90.4 |
| SmolLM2 1.7B | BANKING | 92.5/86.8/73.1 | 31.5 → 92.4 | 80.6 → 52.6 | 83.0 → 52.6 | 59.4 → 87.1 |
| OLMo 2 7B | CLINC | 97.0/95.0/88.6 | 31.7 → 98.3 | 86.4 → 54.7 | 90.4 → 54.7 | 72.1 → 97.2 |
| OLMo 2 7B | BANKING | 96.5/94.4/88.9 | 29.7 → 96.5 | 89.1 → 36.2 | 90.9 → 36.2 | 65.0 → 95.4 |

On the B default, the largest absolute change vs Blank was 3.2 points. On A F the worst individual change relative to Blank was −8.8 on SmolLM2 BANKING seed 23 despite the mean loss of 4.5. Heterogeneity also appears for new F in OLMo 2 7B on BANKING. The blank-minus-unrelated contrast is 42.4 / 39.5 / 82.1 points across splits. Do not generalize from two sizes to a scaling relation.

Seeds 11, 23, 47 and full ledger from 122. 36 additional runs using 123 protocol and matching 125 second-stage training. Pinned weights env/olmo7.json and env/smol17.json, scripts src/cl_delta_train.py, src/cl_retain_report.py, logs/cl_128*_commands.txt. Tables results/cl/cross_{olmo7,smol17}/{runs,paired,diff,examples,costs}.csv, and results/cl/replay_olmo1/{runs,paired,diff,examples,costs}.csv for the earlier work. CPU checks 7773739 and 7773853 reproduced all raw scores, original schedule hashes and 72 paired contrasts per model. These are development results on previously opened test data.
