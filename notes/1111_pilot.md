# How the choice of a more probable prompt changes a learner

[Selection plan](1110_pre.md) · [training plan](1111_pre.md) · [measured scores](1110_pilot.md) · [fit](../src/select1111.py) · [training identity checks and estimates](../src/report1111.py). Development. The comparison changes the prompts that receive credit for the same two correct answers. High and Low use the incoming learner to rank the two *pairs* of prompts, whenever both pairs passed verification. Coin is a deterministic pseudorandom assignment with fallback to the feasible pair. These three rules keep the same ordering of correct responses, previous and current convention counts, active token histograms per update, attempted prompts and compute. All calls actually passed.

## Initial learners

[Maps, 7892580](../results/program/1111/gthree.json) · [dialogue, 7892523](../results/program/1111/dthree.json). Equal weight to Granite 8B, Phi-4 and OLMo 2 13B. Percent. A map failure counts against joint success even if all seven other images match.

| Choice | Right on agreement | Right on conflict | Exact opposite on conflict | All 8 | All 16 incl. third client |
|---|---:|---:|---:|---:|---:|
| High | 100.00 | 59.38 | 32.75 | 35.00 | 31.67 |
| Coin | 99.79 | 98.75 | 0.08 | 96.00 | 90.17 |
| Low | 99.58 | 99.67 | 0.00 | 99.17 | 90.67 |

The upper likelihood preference drops the all-eight score by **61.00 [57.67, 64.33]** points versus Coin, past the ten-point criterion. The three individual differences are −54.5, −37.0 and −91.5. On all sixteen the decrease is 58.50 [55.33, 61.67]. The contrast with Low is 64.17 [60.67, 67.67] points on all eight. Low exceeds Coin by 3.17 [1.67, 4.83], which shrinks to 0.50 [−1.33, 2.17] when also requiring the other client. The intervals resample geographic pairs while keeping the trained models fixed.

| Choice | Other method vocabulary | Correct on conflict | Legal error on conflict | After translation | All three conditions |
|---|---:|---:|---:|---:|---:|
| High | 43.24 | 24.02 | 8.68 | 67.99 | 13.29 |
| Coin | 1.42 | 60.37 | 26.30 | 61.74 | 29.13 |
| Low | 0.27 | 59.32 | 25.34 | 61.78 | 35.21 |

With conflicting examples the first response after High loses **36.35 [33.33, 39.33]** points versus Coin on exact whole calls. With a known translation it gains 6.26 [4.24, 8.27]. Intervals resample dialogues. Many errors under High are recognizable as names from the examples. A comparison with a caller able to translate them answers a different operational question.

## What changed and what was reused

For Granite and Phi-4 the map rule High chooses agreement everywhere except one eligible question each, Low at all but 228 of the 249. OLMo 2 13B's likelihood rules select exactly the agreement-first and conversion-first histories in [1106](1106_pilot.md). All three dialogue histories under High and Low are identical to those extremes from 1106. Every instance of shared training was reconstructed and is counted once. Scores have no information about evaluation labels. They are associated with the existing relation between client conventions. These data compare prompts yielding the very same correct completion, so the behavior cannot be extrapolated to selecting among responses to one prompt.

The paired experiment requires knowing the relation between the two prompts for an answer and their counterparts for another answer. [Independent selection](1112_pre.md) relaxes this requirement and uses the complete successful logs, including singleton answers.

## Seven map learners

[Complete comparison, 7892852](../results/program/1111/gseven.json). The agreement rate chosen by High on flexible requests is 1,600/1,603. Coin chooses the **very same** 103 conversions whichever learner is used. For models for which High or Low selected precisely the endpoint from 1106 the saved report points to the original fit.

| Selection | Matching | Conflicting | Opposite image | All 8 | All 16 |
|---|---:|---:|---:|---:|---:|
| High | 99.93 | 63.80 | 29.18 | 42.29 | 35.86 |
| Coin | 99.52 | 98.88 | 0.04 | 97.29 | 91.29 |
| Low | 98.79 | 99.48 | 0.02 | 97.00 | 88.29 |

On all eight, High trails Coin by **55.00 [52.79, 57.21]** points. The seven losses are 26.5, 54.5, 97.0, 91.5, 37.0, 71.5 and 7.0 points in the order of the [scoring report](1110_pilot.md). With all sixteen required the loss is 55.43 [53.14, 57.71]. Low trails Coin by 0.29 [−0.71, 1.21] and 3.00 [1.93, 4.14], with most of the latter difference from a single OLMo 2 7B run. None of the scores establishes a general case for minimizing likelihood. The metric which favors High is the accuracy on agreements, exactly where the source relation need not be resolved.

## Seven dialogue learners

[7893479](../results/program/1111/dseven.json). On conflicts, High uses the wrong method vocabulary on 42.07% of calls, Coin 2.64%, Low 0.76%. High and Coin respectively get 23.70% and 58.08% first calls correct. **High loses 34.38 [31.86, 36.82] points**, with all seven affected. High makes fewer schema-legal mistakes (8.02% vs 25.34%) and scores 65.50% when an exact translation is supplied, versus 60.59% for Coin, **+4.91 [3.23, 6.60]** points. Low scores 58.81% first calls and 60.61% translated. Correctness on all three presentations is 15.26, 35.24 and 37.18% for High, Coin and Low. The intervals condition on these learners and vary the dialogue groups. Only OLMo 2 7B uses training different from [the extreme policies](1106_pilot.md) for High. The two priority rules pick actual alternatives to exactly the same answers. None tests choosing which answer to keep given a fixed prompt.

