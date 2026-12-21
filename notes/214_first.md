# First controlled free-text memory result

16 December 11:54 UTC. [Plan](214_note_pre.md) · [eligibility and leakage audit](214_audit.md) · [reader design](215_reader_pre.md). CPU 7790202 and 7790304 checked the full ten endpoints under two histories in each of [1B](../results/cl/notes_olmo1_first/metric_mean.csv) and [7B](../results/cl/notes_olmo7_first/metric_mean.csv). One development partition 401 only, 32 synthetic people per phase. The figures show correct original note after normalization, in percent. Four prompts per person.

|7B endpoint|Free|Best of 32|Centered|Assignment over 32|Assignment over 64|Centered assignment over 64|
|---|---:|---:|---:|---:|---:|---:|
|Initial|100|100|100|100|100|90.6|
|Steady|9.8|53.1|70.3|82.8|73.4|46.9|
|Shuffle|0|6.2|20.3|43.8|42.2|6.2|
|Familiar|0|10.9|26.6|37.5|21.9|15.6|
|Permuted|0|4.7|3.1|7.8|7.8|3.1|

The model had learned the exact notes on the acquisition task. In contrast to the generated tool calls, stable practice failed to restore any exact free recall in this partition. The much better result with the 32-note list requires an external inventory of supervised notes. Importantly, the raw assignment over a mixed bank of 32 old and 32 distractors also works. Centering that rectangular bank can remove useful information about which completions were ever learned. With 1B the corresponding Steady results for free writing, 32-way assignment and uncentered and centered 64-way assignments are 10.2, 95.3, 89.1, 48.4. At Shuffle they are 0, 28.1, 29.7, 3.1.

The independent 7B reader can use true notes in the [reference experiment](215_reference.md). The generated and retrieved notes need separate testing. CPU 7790324, 7790340 prepared and verified 5,868 distinct reader prompts for 1B. CPU 7790547, 7790549 verified 5,596 for 7B. The first two downstream jobs are in wave034. Remaining five partitions per model are still required. No choice of centering, prompt count or bank has been changed on this outcome.
