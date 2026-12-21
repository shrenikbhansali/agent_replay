# Spending the scoring budget on practice beats the selector here

20 December 2026 • [Design](567_pre.md) · [Matched experiment](564_results.md) · [Readout plan](568_pre.md) · [Practice audit](../results/program/569/olmo7/bank1/I/UGENVJ/summary.csv) · [Performance](../results/program/572/olmo7/bank1/I/spend/UGVJ/summary.csv) · [Effects](../results/program/572/olmo7/bank1/I/spend/UGVJ/effects.csv)

The proposed selector G has **no compute advantage on this development stream**. The particularly informative control V replaces G's pre-update scoring of replay candidates with twice as many slots sampled uniformly. It retains the same post-update procedure-fitting algorithm. The threefold version J also uses a cheaper controller, so it changes two things. The [original matched-update comparison](564_results.md) remains the primary one. V and J were specified before reading it.

## Scores and cost

OLMo 2 7B Instruct, one draw, interleaved order, common authored feedback, equal weight for each of three environments and six releases on a 528-request recurring panel. The learning histories and store capacities coincide across all four arms. All four fits used an H200. Old actions occupy 25% of slots. Two passes over every slot give the listed update counts. Unique counts use distinct command record IDs over the entire run. Time excludes the initial shared warm start, evaluation, verification and queue time.

| Training arm | Slots | Unique | Updates | Run seconds | Estimated needed seconds | Success | Final release | Calls/game |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform U | 2,304 | 2,154 | 288 | 1,474 | 958 | 60.88% | 63.49% | 5.07 |
| Selective G | 2,304 | 2,143 | 288 | 1,457 | 1,447 | 61.67% | 63.33% | 5.00 |
| Uniform V | 4,608 | 4,100 | 576 | 1,417 | 1,408 | 63.15% | 64.92% | 4.86 |
| Uniform J | 6,912 | 5,746 | 864 | 1,379 | 1,369 | 64.09% | 65.30% | 4.44 |

The needed-time estimate sums stage times and credits U with half its measured scoring time for the first pass, which it could skip. G, V and J use two, one and zero scoring passes respectively. V and J took about 97% and 95% of G's stage time. This estimates a wall-clock trade on these devices. Training compute, FLOPs, sample diversity and token totals are different. G used 3.14 million padded positions in training and 17.51 million positions for scoring. V used 6.23 and 8.75 million respectively. J used 9.32 million and zero. All 4,608 slots in V were distinct within their release. J used 6,758 distinct records when counting a reused record once in each release in which it appeared. See [per-stage costs](../results/program/569/olmo7/bank1/I/UGENVJ/stages.csv).

## What changed

V minus G was +1.48 points [0.39, 2.53] in average success, from +3.61 in ALFWorld, +1.39 in BabyAI and −0.56 in WebShop. The last release alone gives +1.59 [−0.43, 3.66]. J minus G averaged +2.42 [0.89, 3.97] with 0.56 fewer calls per goal [0.12, 0.95]. V and J differ by 0.94 points in favor of J [−0.53, 2.35]. These are paired, conditional 95% intervals clustered as in 564, with the repeated observations collapsed within a game. Training runs are fixed. The demonstrated policy still averaged 66.33% with zero LLM calls and the initial deployed agent averaged 57.88%.

Use V as the simple compute control whenever a future selector scores all candidates twice. Put J on the cost frontier and cross the procedure for attribution. No positive claim can rely on leaving either one out. A promising direction is to change the target of practice when a named operation becomes available, since more uniform rehearsal of the original command sequence is already strong. The proposal still has to beat a stable procedure with a trained request interpreter.
