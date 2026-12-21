# Finding evidence in the original user messages

[Plan](204_lexical_pre.md), CPU 7788158. [Metrics](../results/cl/dolphin_rank/lexical_mean.csv) and [persona splits](../results/cl/dolphin_rank/lexical_persona.csv). Full ordering fingerprint ae786f12bbc91302de2bbe60376ac3c804650981df725294fbd74be79b8efda0. Includes all 600 tests across the 13,539 active sessions. All but 29 of the 3,400 Morgan session texts are unique. Other personas have no duplicate sessions. Keep every session. Median word counts are 73, 78 and 76. The maximum is 2,616 words. No prefixes or answer labels are shown to these lexical methods.

|Method|MRR|Hit 1|Hit 5|Hit 8|Hit 16|Recall 16|All 16|Hit 64|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|BM25|40.30|27.33|54.17|62.33|70.67|64.72|59.00|86.33|
|TF-IDF|38.46|25.83|51.83|61.00|72.33|65.58|59.33|86.67|

Percent. A hit finds at least one source, recall counts the fraction found per task, all requires every listed source. This leaves room for reranking while ruling out the use of a small, answer-guaranteed candidate set as the only endpoint.
