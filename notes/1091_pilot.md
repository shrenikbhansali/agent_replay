# Picking a checkpoint with four practice questions

[Plan](1091_pre.md) · [worker](../src/choose1091.py) · [reconstruction](../src/report1091.py) · [all 14 trajectories](../results/program/1091/primary.json) 7890220. Development. At steps 8, 16, 32, 48 and 64 of one training trajectory, score the two approved answers on four familiar practice cases. Mask removes a client identifier from one role while retaining the order description. The choice is sealed before greedy evaluation. The two training orders are new. The seven students, initial histories and evaluation regions are shared with earlier experiments. No new service call contributes to the choice.

| Choice | All 16 maps | Familiar eight |
|---|---:|---:|
| Mask | 93.11 | 97.50 |
| Full descriptions | 90.21 | 96.96 |
| Correct answer likelihood | 82.43 | 95.32 |
| First differing token | 89.61 | 96.39 |
| Step 32 | 87.57 | 97.00 |
| End | 91.50 | 98.54 |
| Uniform expectation | 83.66 | 93.54 |
| Best checkpoint per run by hindsight | 93.96 | 97.68 |

**Mask misses the planned three-point gain.** Its change over End on all 16 is +1.61 [0.93, 2.29], with −1.04 [−1.54, −0.57] on the familiar eight. The best single time by hindsight is step 64. Mask returns that step eight times. It gains 17.5 on one OLMo 2 13B trajectory and 10.5 on one Phi-4 trajectory, while losing 6 on the other Phi-4 order. On OLMo 2 13B in the first case an improvement from 35 to 52.5 on all sixteen costs nine points on the familiar eight. Intervals jointly resample 200 geographic pairs and keep all trajectory choices fixed.

The Mask score uses 320 teacher-forced strings over the five times per trajectory, 77,680–86,960 unpadded prompt-plus-answer tokens, counting both candidates separately. Full is an extra comparison in the study. The selector also costs a return to the selected checkpoint after training. [1087](1087_pilot.md) used an entire set of candidate training orders. These studies suggest that the redacted practice score contains some information, but a dependable advantage over the end of training remains unestablished.

[Initial](../results/program/1091/early.json), [first pair](../results/program/1091/firstboth.json), [six](../results/program/1091/small.json) and [13B](../results/program/1091/thirteen.json) reports 7889128–29, 7889200 and 7889544 overlap this panel.
