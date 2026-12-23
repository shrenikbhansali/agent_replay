# 1182 · A clock can substitute for memory given enough time

[Design and helper definitions](1182_pre.md) · [Checked paired outcomes](../results/program/1182/assisted.json) · [Analysis code](../src/report1182.py)

Use the same assisted-practice adapters on the same 120 ALFWorld development games, changing the deployment rule. The clock cycles through a permutation of public locations, advancing every turn regardless of progress. It reads neither archived counts nor a visited set. Global uses archived pickup frequency by location type. Memory additionally conditions on the object. Both count-based rankings exclude places the agent has reached.

| Model | No line | Empty | Repeat | Clock | Count trips | Unvisited | Global | Memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 68 | 69 | 32 | 110 | 105 | 103 | 114 | 114 |
| Qwen3-8B | 68 | 68 | 61 | 116 | 112 | 109 | 114 | 115 |
| Phi-4 14B | 82 | 83 | 71 | 111 | 111 | 113 | 114 | 115 |

These counts are completion by move 50. Relative to the clock, full memory is worth +3.33 [−1.68, 8.16], −0.83 [−3.65, 1.85] and +3.33 [0.00, 7.27] percentage points respectively. A fixed destination is worse than silence in all three families. Simply restoring a line without a suggestion accomplishes little.

Time to completion changes the interpretation. By move 10 the memory advantage over the clock reaches +40.83 [26.21, 53.13], +38.33 [24.62, 49.60] and +36.67 [21.24, 50.00] points. It saves 9.19, 8.32 and 7.97 capped moves respectively. Adding object-specific evidence to global counts gives zero or one further win by move 50. Its intervals for fast completion and for cost all include zero.

For these agents, providing a changing next destination accounts for much of the final success recovered by assistance. Pickup statistics can still make search substantially faster. The deployment effect of deleting a memory system by itself overstates evidence for the unique value of the facts it stores. All three comparisons use a single training seed and 10,000 paired resamples of 46 rooms. No equivalence claim follows from a wide interval containing zero. Analysis job 7929985 used bx047 and bx049.
