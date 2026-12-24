# Single-pass archive checks

[Plan](1237_pre.md) · [Collector replay](../src/redraw1237.py)

Before fitting any student, CPU jobs 7949557 and 7949560 checked all six logs under all three renderings. For each log and tokenizer, the answer token sequence, update index, target length and input length of **every individual presentation** matched between Logged, Mirror and Redraw. The checks also exercised a synthetic first success whose second result could not be read.

The first 1,480 Spider tasks under the fixed enrollment hash contain 702 distinct ties, 558 unique winners and 220 exact duplicates. Of the original eligible tasks this omits one distinct tie and one unique winner. There are 1,260 tasks with two distinct proposals. All 720 arithmetic tasks have distinct drafts, with 692 ties and 28 unique winners.

| Training data | Seed | Hypothetical checks on successful tasks | Distinct proposals | Winner first, Logged | Mirror | Redraw |
|---|---:|---:|---:|---:|---:|---:|
| Spider | 119301 | 1,779 | 1,260 | 961 | 299 | 658 |
| Spider | 119302 | 1,775 | 1,260 | 965 | 295 | 612 |
| Spider | 119303 | 1,770 | 1,260 | 970 | 290 | 634 |
| GSM8K | 119301 | 737 | 720 | 703 | 17 | 349 |
| GSM8K | 119302 | 731 | 720 | 709 | 11 | 350 |
| GSM8K | 119303 | 734 | 720 | 706 | 14 | 360 |

Winner means the answer actually retained. Exact duplicates remain in optimization but have no identifiable position, so they are excluded only from the final four columns. Counts of checks concern the simulation. In this experiment both candidate scores were already available.

All SQL treatments use 537,749 OLMo input tokens or 545,272 Qwen input tokens in 185 steps. All arithmetic treatments use 254,253 OLMo input tokens or 278,314 Qwen input tokens in 90 steps. The contents of the recorded answer can vary across logs. Within each log, Logged and Redraw have identical accepted solutions, one copy per question.
