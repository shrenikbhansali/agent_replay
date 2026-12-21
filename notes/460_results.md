# Wave 0. Historical checks passed

[Plan](460_pre.md) · [Reproduction wrapper](../src/repro460.py) · [Independent assignments and vote](../src/audit460.py)

The 7B and 1B studies [439 and 458](439_results.md) and the [459 transfer contrasts](448_results.md) reproduced from archived outputs. Re-running the original pooling and analysis functions into fresh directories gave byte-identical results on all 14 CSVs. The [7B](../results/program/460/7_7843018/complete.json), [1B](../results/program/460/1_7843019/complete.json) and [factor](../results/program/460/factor_7843020/complete.json) receipts carry input and output hashes. Selection, model fitting and neural generation were not rerun in this check.

The [independent implementation](../results/program/460/audit_7843080.json) checked all 268,704 panel submissions against stored model choices, recalculated plurality from execution fingerprints and validated all 2×2 table entries. It recovered the 7B related training by memory assignment interaction of −4.153 points for coverage, −2.827 points for voting and −3.367 points for submitted accuracy. The independent training-draw assignment by example assignment interaction was −1.698 for coverage and −1.170 for vote. Keys counted per slot included the adapter, draw and specific sampled output. Corrupting the assignment weight broke the check as required.

The first implementation of this audit chose the second candidate when all three fingerprints agreed. A deliberately inconsistent synthetic fixture with different correctness for identical fingerprints caught the tie error. After correction the new checker selected the first candidate and passed the full 343-case synthetic grid before starting the historical audit. [Failure](../logs/ed-ind460-7843063.log) · [Verified run](../logs/ed-ind460b-7843080.log). Historical choices and results did not change.

This closes the reproduction component. Independent data and intervention checks are still needed. The first new board uses a stratified subset of the familiar Spider training-source development partition and no official validation data. See [461](461_pre.md).
