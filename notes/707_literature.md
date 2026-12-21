# How to reproduce the rehearsal draw in STE

20 December 2026 · [ACL 2024, §4.4 and Appendix B](https://aclanthology.org/2024.acl-long.570.pdf) · [Release](https://github.com/microsoft/simulated-trial-and-error/tree/672459460e5985c2f0c25f30de8bde9052748532) · [Independent reconstruction](../src/replay707.py) · [Checksums and counts](../results/program/707/verified.json)

STE is a particularly useful reference for continual tool learning. It assigns 50 tools to four successive batches. Table 3 and the surrounding text describe rehearsal from earlier APIs and 2,000 general Flan-V2 examples every round. The authors also test general capabilities with MMLU and BBH. The [continual training launcher](https://github.com/microsoft/simulated-trial-and-error/blob/672459460e5985c2f0c25f30de8bde9052748532/llama-recipes/jobs/run_ft_CL.sh) specifies two epochs and an expanded vocabulary of action symbols. The [transformation](https://github.com/microsoft/simulated-trial-and-error/blob/672459460e5985c2f0c25f30de8bde9052748532/llama-recipes/data_proc_format.py#L6-L105) includes a call and a separate final response conditioned on an observation. It uses a general tool-mode system message. The single API associated with the raw teaching example need never be given as the answer key in a list.

## What the source actually samples

The text suggests 10% within each API. In the code, for each older batch independently, select round(0.1 × batch size) without replacement, using NumPy's legacy RNG initialized with the batch's zero-based index. A batch contributes the same subset whenever it is revisited. The following reconstruction matches the file hashes at the pinned commit, without running the original program. Counts are before epochs, after duplicate expansion for the two targets where specified.

| Round | New APIs | New records | Old records | APIs covered by old records | Call and response rows | With general rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 12 | 1,740 | 0 | 0 | 3,480 | 5,480 |
| 2 | 13 | 1,825 | 174 | 12 | 3,998 | 5,998 |
| 3 | 12 | 1,467 | 356 | 25 | 3,646 | 5,646 |
| 4 | 13 | 1,738 | 503 | 37 | 4,482 | 6,482 |

Across 6,770 source records there are 6,712 distinct case- and whitespace-normalized requests. No API is repeated between arrival batches. Of the earlier records 174 are used three times, 182 twice and 147 once for a total of 1,033 read positions drawn from 503 distinct records. All 37 historical APIs are covered, though 33 have a different number of examples from a separately rounded per-API sample. The actual fractions range from 4.65% to 15.43%. An independent permutation reproduces each sample exactly. The same file of 2,000 distinct general examples supplies all four rounds. [API counts](../results/program/707/api.csv) · [Sample fingerprints](../results/program/707/batches.csv) · [Schedule](../results/program/707/rounds.csv)

## Implication

Use fixed 10% rehearsal as a historically grounded, low-memory schedule. Report its growing capacity and total reads at each checkpoint. If we partition teaching queries for exploratory assessment, recalculate the draw on teaching rows alone before exposing any history. Include a menu-free system. Canonical textual calls, shorter training, different architectures, dropping general examples, or training without the separate observation-conditioned answer are adaptations. No author evaluation file or service call was needed. A local call match does not measure whether the call succeeds or the final answer is correct.
