# Initial retrieval check

16 December 10:18 UTC, before an additional stage has been fitted on any acquisition checkpoint. [Plan](206_ground_pre.md) · [Inputs](206_audit.md). CPU 7788650 verified the readouts on six constructed panels using real layouts. CPU jobs 7788969 and 7788970 audited six acquisition runs on seed 301. All truth was read after fitting in the independent report. The tests preserve all 600 requests and one occurrence with duplicate text. The unconditionally attainable ceiling is 50.67%. Values are percentages. [7B](../results/cl/ground_olmo7_pilot/scores_mean.csv) · [1B](../results/cl/ground_olmo1_pilot/scores_mean.csv).

| Model and condition | Direct, four displays | Natural | Every | Choose first physical | Pooled | Held direct |
| --- | ---:| ---:| ---:| ---:| ---:| ---:|
| 7B original | 17.88 | 16.17 | 2.67 | 20.21 | 21.50 | 34.01 |
| 7B learned | 31.87 | 30.00 | 19.50 | 23.96 | 35.17 | 78.49 |
| 7B position shortcut | 13.21 | 27.83 | 0.00 | 100.00 | 14.00 | 25.00 |
| 1B original | 11.62 | 8.33 | 0.33 | 13.63 | 10.50 | 24.71 |
| 1B learned | 13.21 | 12.17 | 0.00 | 24.83 | 14.50 | 25.58 |
| 1B position shortcut | 13.21 | 27.83 | 0.00 | 100.00 | 15.67 | 25.00 |

The position-balanced 7B model improves on both within-source held requests and external source selection. Improvement over using the actual upstream order on natural prompts is modest. On Alex it loses 1.5 points. Pooled accuracy over the 304 covered cases reaches 69.4%, compared to upstream 54.9%. This experiment measures one listed chat session. The 1B results offer no convincing acquisition. Keep both sizes and all three seeds, without parameter changes. Treat an apparent recovery in the absence of acquisition as weak evidence.
