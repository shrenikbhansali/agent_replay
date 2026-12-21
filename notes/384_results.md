# What did the three-generation agents actually buy?

December 17 at 11:58 UTC. First seed 3841. [Design](384_loop_pre.md) · [Replay across CPUs](392_replay.md) · [Analysis](../src/loopstats.py) · [1B](../results/skills/spider/learn348/teaching381/loop384/stats_384_1_3841) · [7B](../results/skills/spider/learn348/teaching381/loop384/stats_384_7_3841) · [Replication](388_pricing_pre.md).

All twelve agents finished and passed independent replay. The first 7B replays stopped on identical-score retrieval ties. We recovered exact lists on a matching math kernel and required every original assertion. Scripts and outputs are in [the ledger](../QUEUE.md). We report realized counts, without extrapolating to other training seeds.

### Service and learning

There are 4,311 requests in three blocks. Served is the number answered correctly during learning. Conditions with different histories subsequently generate different drafts. Losses and recoveries compare actual submissions with the incumbent of **that same agent** on its actual states. W counts distinct questions used to update weights, M counts demonstrations admitted, H counts grades released for controller fitting. The last three columns are accuracy percentages of submitted answers on the same 1,244 development questions after each round. Starting points are 17.77% at 1B and 45.18% at 7B.

| Model | Method | Served | Lost | Recovered | W | M | H | After 1 | After 2 | After 3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1B | Paired | 974 | 18 | 12 | 144 | 36 | 2,041 | 25.00 | 29.74 | 32.23 |
| 1B | Flat | 989 | 13 | 15 | 144 | 36 | 2,041 | 26.69 | 29.02 | 33.12 |
| 1B | Ordinary | 962 | 50 | 23 | 144 | 36 | 2,058 | 25.64 | 29.02 | 31.75 |
| 1B | Greedy | 991 | 0 | 0 | 144 | 36 | 2,195 | 26.05 | 29.10 | 32.07 |
| 1B | All | 1,103 | 0 | 0 | 1,103 | 1,103 | 2,355 | 28.86 | 35.45 | 36.66 |
| 1B | Weighted | 964 | 54 | 26 | 144 | 36 | 2,037 | 25.48 | 29.34 | 32.88 |
| 7B | Paired | 2,125 | 91 | 32 | 384 | 72 | 3,343 | 51.13 | 53.30 | 54.66 |
| 7B | Flat | 2,084 | 99 | 30 | 384 | 72 | 3,343 | 51.13 | 52.49 | 53.30 |
| 7B | Ordinary | 2,106 | 164 | 88 | 384 | 72 | 3,344 | 51.69 | 54.02 | 53.86 |
| 7B | Greedy | 2,185 | 0 | 0 | 384 | 72 | 3,761 | 51.05 | 54.02 | 54.58 |
| 7B | All | 2,305 | 0 | 0 | 2,305 | 2,305 | 3,849 | 54.02 | 57.23 | 58.92 |
| 7B | Weighted | 2,089 | 184 | 89 | 384 | 72 | 3,323 | 50.24 | 53.94 | 55.55 |

### Matched learning histories

Replay the exact unredirected virtual actions and apply the *same* admission coins as paired. The reference records are identical on every block, including the exact SQL payloads and harness feedback. The future model and memory can be identical by using the same learning randomness. We reused saved states and altered the actions at evaluation time. No second training run is needed for this counterfactual. At 7B, 242 redirected submissions change service from 2,065 to 2,125. At 1B, 81 change 952 to 974. Integrating over each virtual draw while holding its actual prior state fixed gives expected increments of 60 and 20 respectively. Flat gains 35 and 13 correct submissions with the same histories. Correctness of each redirection is unknown at the time of the decision. The total can be negative on other worlds.

### What this does not establish

The distinct baseline called ordinary admits all observed successes up to capacity. Paired improves service against ordinary by 19 and 12 in these two separate paths. On final development questions it improves by 0.80 [−0.48, 2.02] and 0.48 [−0.93, 2.06] points. Against greedy it gains only 0.08 [−1.59, 1.74] and 0.16 [−1.47, 1.97], while serving 60 and 17 fewer correct answers during learning. Against weighted, paired changes final accuracy by −0.88 [−2.61, 0.83] and −0.64 [−2.70, 1.15]. Paired and flat have identical W and H at the first block and different memory content. Their final differences have opposite signs across sizes. All intervals resample 28 development databases with 10,000 draws. They condition on one training seed and no simultaneous correction.

Removing both practice and demonstration caps beats greedy by 4.34 [2.23, 6.63] and 4.58 [2.25, 7.20] points. It teaches for 289 versus 48 steps at 7B, and 139 versus 18 at 1B. It increases supervised input tokens from 184,630 to 1,165,720 and 64,266 to 519,479 respectively. At 7B elapsed GPU job time through the last stage was 1,813 versus 1,649 seconds because generation dominates runtime. The storage and training advantage of smaller archives is real, but a sixfold reduction in training examples is very different from a sixfold reduction in system cost. There is no evidence here of a dominant balanced policy. See the theory for the different question of the cheapest way to produce **specified** learning records.
