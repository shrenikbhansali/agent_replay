# The same SuperNI task can have a different target

20 December 2026 · [Training file audit](../src/overlap574.py) · [Verified tables](../results/program/574/exact.json) · [Replay audit](501_results.md) · [Length-matched study](533_results.md) · [Sensitivity protocol](575_pre.md).

## Is this the same task sequence?

[SAPT, ACL 2024](https://aclanthology.org/2024.acl-long.625/) uses two distinct 15-task suites, SuperNI and Long Sequence. [EBS, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2462/) §4 follows SAPT for task selection, sampling and two orders per benchmark. [FOREVER, ACL 2026](https://aclanthology.org/2026.acl-long.1144/) includes SuperNI. This audit checks exact training members in two public repositories. It makes no assertion about which version produced a paper table.

CPU run 7847949 compared both SAPT order specifications for [T5](https://github.com/circle-hit/SAPT/blob/52a52b920324c656bdb6dac08e43dc600ba22f21/gen_script_superni_t5.py#L26-L59) and [LLaMA](https://github.com/circle-hit/SAPT/blob/52a52b920324c656bdb6dac08e43dc600ba22f21/gen_script_superni_llama.py#L26-L59) to the [FOREVER orders](https://github.com/WoodScene/FOREVER/blob/bbeb549a21e59d9490f20a2b02099ee766a67f48/utils/dataset_order.py). Both pairs agree on all 15 task IDs in order. Each package contains exactly 11,741 training IDs. Matching by task and ID gives 11,741 identical input strings. Matching by row position would align only four IDs. All 9,578 examples for 12 tasks with list-valued SAPT answers have their FOREVER answer in the corresponding list. Three tasks have scalar strings as SAPT outputs.

| SAPT task | Matching training records | Observed mapping into FOREVER | Reading |
|---|---:|---|---|
| 363, movie sentiment | 1,000 | 530 POS → P and 470 NEG → N | One-to-one relabeling. The prompt changes accordingly. |
| 1687, tweet sentiment | 1,000 | 499 positive → p and 501 negative → n | One-to-one relabeling. The prompt changes accordingly. |
| 875, emotion classification | 1,000 | 163 sadness → surprise, 178 surprise → surprise, other 659 unchanged | Six labels become five. No inverse recoding exists. |

Both [SAPT 875](https://github.com/circle-hit/SAPT/blob/52a52b920324c656bdb6dac08e43dc600ba22f21/CL_Benchmark/SuperNI/task875_emotion_classification/train.json) and [FOREVER 875](https://github.com/WoodScene/FOREVER/blob/bbeb549a21e59d9490f20a2b02099ee766a67f48/data_superni/train/task875.json) use a task definition referring to six classes and enumerating five. SAPT training labels include sadness even though it is missing from the enumeration. The other release lacks that training target. Do not assume either file is definitive. A valid comparison has to fix the instruction, target ontology and grading together. Both orders end with this task, so the discrepancy can affect the model after the last update even when the reported mean excludes that task.

**Audit correction.** Preliminary inventory 7847928 used Python membership for both lists and strings, which admits an abbreviation as a substring of a longer answer. Its file training.json is superseded. The final audit treats a scalar as a singleton answer set, counts exact matches and emits the complete mapping of each scalar label. File exact.json is authoritative. The 163-to-one-label discrepancy survived this correction.

## Consequence for the campaign

Keep the original results tied to the exact FOREVER training release. The matched rehearsal comparison uses the same targets for both conditions. Do not describe its estimate as invariant to the final task. Revisit all earlier checkpoints before that update, with no retraining or changed data. Preserve the original score and give the sensitivity separately. Include the entire learning matrix and release hashes. No official validation or test split entered this check.
