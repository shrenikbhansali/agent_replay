# Full rehearsal and matched adapter comparisons

2026-12-15, development follow-up 125–126. All contrasts are paired within seeds 11, 23 and 47, averaged within dataset. Percentages in CLINC / BANKING order, OLMo 2 Instruct 1B. Prior plans 125_rehearsal_pre and 126_lora_pre. See 123_124_results for glossary. Features are realistic utterances and simulated organizations. These are controlled tests of sequential instruction tuning.

## Complete old replay

| History | Old ordinary | Old F | Old all five | New ordinary | New F | New R | New all five |
|---|---|---|---|---|---|---|---|
| Warm | 92.7 / 94.4 | 88.6 / 86.8 | 72.8 / 75.6 | 34.2 / 32.4 | 82.8 / 81.0 | 21.5 / 23.4 | 15.6 / 17.9 |
| Blank | 95.3 / 95.9 | 90.0 / 92.8 | 81.1 / 84.4 | 96.3 / 95.8 | 79.2 / 82.3 | 80.1 / 74.9 | 63.1 / 62.2 |
| Irrelevant | 94.7 / 95.7 | 90.3 / 92.9 | 81.8 / 84.1 | 96.1 / 95.4 | 48.3 / 37.9 | 94.4 / 93.4 | 45.9 / 35.4 |

125 primary passes on both. Compared to warm, all six irrelevant histories improve old ordinary, old F, old all-five and new ordinary, yet new F drops in all six. This is the most informative observation so far. Retrospective tests and ordinary acquisition would rate these histories highly. The two histories have different input lengths. A shift toward ignoring all bulletins also helps the resistance score. Complete replay here means one fresh permutation of all old training examples, interleaved with equal exposure to all new examples. It supplies genuine changes only for old services. It need not remove interference or reproduce a joint optimum.

Confirmatory memos at 1:8 rehearsal improve target F over irrelevant from 37.1 to 46.6 and from 28.2 to 53.3, while R falls 92.3 to 90.0 and 94.1 to 80.9. Both joint forecasts fail, the first on gain, second on guarding R. Acting on an actual conflict in training remains valuable. The mixed example gives 90.6 / 89.6 F and 88.9 / 88.9 R at this cost but requires labeled exceptions.

## Alternatives with the same unrelated new logs

| Approach | Old all five | New ordinary | New F | New R | New all five |
|---|---|---|---|---|---|
| Extra rank, no replay | 0.3 / 0.6 | 96.4 / 96.2 | 0.6 / 1.4 | 95.0 / 94.3 | 0.1 / 0.5 |
| Orthogonal, no replay | 2.2 / 0.9 | 96.3 / 94.8 | 2.0 / 2.6 | 93.9 / 91.3 | 0.8 / 0.9 |
| Ordinary, 1:8 | 56.1 / 55.3 | 97.0 / 96.1 | 37.1 / 28.2 | 92.3 / 94.1 | 32.3 / 26.4 |
| Orthogonal, 1:8 | 48.7 / 42.6 | 95.6 / 93.3 | 41.7 / 35.4 | 90.1 / 86.4 | 35.4 / 27.8 |
| EMA, 1:8 | 55.7 / 55.7 | 96.5 / 96.1 | 40.9 / 28.2 | 91.5 / 94.0 | 35.4 / 26.1 |
| One-sided EMA, half weight old | 60.1 / 65.9 | 95.4 / 95.3 | 43.1 / 30.7 | 90.0 / 91.4 | 37.3 / 27.4 |
| CE, half weight old | 61.3 / 69.0 | 95.2 / 95.4 | 46.6 / 35.6 | 90.2 / 91.5 | 40.9 / 32.4 |

126 forecast passes for these adaptations. Use weighted CE as a serious comparator, not just naive tuning. Do not draw general conclusions about O-LoRA and I-LoRA on their native tasks or extensive tuning. Frozen past weights alone did not ensure output stability.

## Record

125 GPU IDs and commands in logs/cl_125_{ids,commands}.txt, CPU report 7773537. 126 in logs/cl_126*_{ids,commands}.txt, CPU report 7773538. Run jobs/cpu.sh src/cl_retain_report.py with replay and retain respectively via sbatch. Results and exact paired gaps in results/cl/{replay,retain}_olmo1. Raw logits, snapshots, environment and code hashes in runs/{delta,retain}_*. The first two parallel-adapter checks 7773286, 7773287 stopped before training because a fresh PEFT adapter defaulted to BF16. Explicitly cast the new adapter to FP32 like the original, assert dtype and identity under reload. See src/prior/cl_retain_126_v1.py and v2 in src, retries 7773295 and 7773296. All resource costs included. Continue to 127 address learning and 128 backbone checks.
