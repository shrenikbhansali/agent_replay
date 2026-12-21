# The retrieval interaction transfers to another task division. The better update depends on the comparison.

20 December 2026 • [Task division](647_pre.md) · [Plan](649_pre.md) · [Training](../src/timing649.py) · [Readout](../src/deploy650.py) · [Execution](../src/roll651.py) · [Analysis](../src/effects652.py) · [Direct reference](../src/primitive653.py)

Use the training-game adaptation of [ExpRAG-LoRA](https://arxiv.org/pdf/2603.18272), Table 4. Simple placement, cleaning and using a lamp supply the first 348 training assignments. Cooling, heating and placing two objects arrive after that. The requests are the first human descriptions in our fixed ordering. We study the **same familiar 120 games** as the [four-plus-two analysis](642_results.md). Sixty games are now assigned to each group. The initial translator sees the earlier procedures and 343 eligible calls. The new procedures have a support threshold of three distinct demonstrations. The fitted updates start again from the corresponding earlier checkpoint at each date. The action vocabulary for all comparisons below contains all six mined procedures.

## What changes with retrieval?

Each row gives wins out of 120 and, in parentheses, among 60 incoming games. M uses ordinary replay. L uses retrieval from the latest archive when replaying examples. Both use the identical 96 incoming and 32 earlier slots, two passes. The first four columns cross this exposure with the choice to use three examples at inference. The interaction is (L − M with examples) − (L − M without examples) on the incoming subset. The last column compares L with examples to M without. Units for the differences are percentage points. Brackets report nominal paired 95% intervals over rooms at a fixed seed and intake.

| Model and demonstrations per new skill | M off | L off | M on | L on | Interaction | Matched advantage of L |
|---|---|---|---|---|---:|---:|
| [7B, 8](../results/program/652/olmo7/7850619/fixed/summary.csv) | 99 (51) | 84 (39) | 96 (46) | 94 (47) | +21.67 [11.11, 34.38] | −6.67 [−19.05, 4.17] |
| [7B, 32](../results/program/652/olmo7/7850618/fixed/summary.csv) | 100 (50) | 77 (30) | 94 (45) | 96 (47) | +36.67 [22.81, 55.00] | −5.00 [−19.64, 7.14] |
| [1B, 8](../results/program/652/olmo1/7850621/fixed/summary.csv) | 90 (44) | 89 (43) | 82 (39) | 87 (43) | +8.33 [−2.04, 19.12] | −1.67 [−9.86, 6.67] |
| [1B, 32](../results/program/652/olmo1/7850620/fixed/summary.csv) | 98 (49) | 89 (39) | 81 (39) | 91 (46) | +28.33 [15.38, 42.00] | −5.00 [−15.56, 3.39] |

At the primary 7B date after 32 demonstrations, L loses 20 incoming wins without memory and gains two with memory relative to M in the same deployment. The cheaper matched M condition still wins three more. With just 24 new and eight earlier slots, M without retrieval wins 102 (51) and L with retrieval wins 93 (45). The 1B numbers are 94 (44) and 84 (39). A simple mixture using retrieval on the second pass only and deploying without it wins 100 (50) at 7B and 94 (45) at 1B on the longer update. This leaves little headroom on the recurring games for another fixed choice.

## What goes stale?

T replays each demonstration with examples available just before it arrived, holding the vocabulary fixed at update time. F always loads examples from the earlier archive. The destination, object and program labels are unchanged. At the 32-demonstration endpoint with the current archive and 96 new slots, T wins 85 (47) and F wins 95 (48) at 7B. With the earlier archive at inference the same T weights win 99 (49). At 1B the same settings yield 88 (46), 89 (45) and 93 (47). The changing return of T makes the history presented to a learner a useful experimental variable. The [first-attempt test](658_results.md) studies what carries over to later requests.

## Interpretation and costs

At 7B, M off and L on use 53,690 and 62,001 prompt tokens over 120 calls and issue 1,671 and 1,619 primitive commands. At 1B the respective input counts are the same and command counts are 1,643 and 1,659. The 7B M-off system wins five games with a different call from the reference triple and loses none with an exactly matching call. At 1B the same counts are 12 and zero. A correct final goal can tolerate some superfluous actions. Use the environment as the primary judge.

The earlier [direct 7B policy](../results/program/653/olmo7/7850532/menu/metrics.json) scores 75 (24) with 3,273 model decisions and 2,629,274 input tokens. The [direct 1B policy](../results/program/653/olmo1/7850530/menu/metrics.json) scores 58 (7) with 3,936 model decisions and 3,154,803 inputs. Both score 51 on earlier requests. They have the public primitive menu and no new demonstrations. They lack the learned high-level vocabulary and the specialized interpreter. A direct system updated with the same later trajectories remains a necessary budget comparison. These reference points cannot attribute gains to a replay method.
