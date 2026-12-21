# Repeating practice after a longer acquisition period

[Plan](184_reopen_pre.md), [OLMo 2 1B](../results/cl/reopen_olmo1_long/pooled.csv), [SmolLM2 1.7B](../results/cl/reopen_smol17_long/pooled.csv). CPU 7785123 and 7785139 each verified all 36 traces, their exact 177 two-pass parents, and the same 182 exercises. Percent at 256 steps.

|Model|Initial exact|Damaged|Unrelated|Agree|Nondefault|Strict Nondefault|Joint Nondefault|A before → after|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|OLMo 1B|89.71|11.95|1.27|1.82|67.84|77.45|67.32|92.94 → 89.10|
|SmolLM2|67.12|3.26|0.29|0.03|24.71|31.75|24.41|88.41 → 73.24|

The OLMo gain is larger than after a single initial pass. Nondefault achieves 72.95, 64.26 and 66.31 across splits, strict 100.00, 77.78, 62.07 on 19, 54, 29 prompts, each with four histories. SmolLM2 reaches 27.44, 20.70 and 25.98 on all, strict 34.21, 31.82 and 27.27 on 19, 33, 11 prompts. Strict pooled rates exceed 25% and each model exceeds controls by at least 20 points. The SmolLM2 all-request rate does not reach 25%, so that result alone does not certify history use. A damage recurs. The earlier SmolLM2 acquisition failure still counts. This comparison was planned after seeing it.
