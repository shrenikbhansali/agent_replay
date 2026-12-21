# SuperNI with movable fields

21 December 2026 · [Design](891_pre.md) · [Implementation](../src/syntax891.py) · [Preflight](../logs/ed-syntax891-7860805.log) · [1B](../results/program/891/olmo1.json) · [7B](../results/program/891/olmo7.json)

Both tokenizers produce identical data and update manifests, including all 7,440 distinct rendered inputs. The loader never opens the assessment reference file. Flipping the order of the task and input fields preserves the token multiset separately with and without a worked example. Every update has two copies of each view. The example attached to a particular presentation is unchanged as we move the two fields. In addition to the total count of tokens, **all seven histories have the same sequence of input lengths, answers, example IDs and padded computation** at every step.

| Order | Steps | Presentations | Input tokens | Target tokens | Padded positions | Probe prompts after 7 / after 15 |
|---|---:|---:|---:|---:|---:|---:|
| 7 | 795 | 6,360 | 1,832,566 | 77,738 | 2,670,426 | 672 / 1,440 |
| 8 | 795 | 6,360 | 1,547,827 | 79,396 | 2,296,640 | 672 / 1,440 |

Of 1,500 teaching and 360 probe questions, 35 and six have their middle shortened. The six probes are three each in tasks 1290 and 511. The shorter example limit affects 25 of 240 bank records. Among the 1,860 distinct source prompts, 217 retrieve a shortened example when available. The largest rendered prompt is 1,322 tokens and the largest target 216 tokens. The two orders give different total exposure because a task introduced earlier is rehearsed more often.

The [1B balanced pilot](../logs/ed-check89217B-7860823.log) and [7B balanced pilot](../logs/ed-check89277B-7860824.log) completed order seven. The two readouts per learner total 2,112 independently reconstructed prompts. Verification used the ungraded generation records, training contract, actual adapter digests and state trace. In-run elapsed times were 207 and 574 seconds. Always use the scheduler's full elapsed time in compute accounting.
