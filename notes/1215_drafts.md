# Math proposals before student training

Study 1215, 24 December 2026 UTC · [Plan](1215_pre.md) · [Population](../results/program/1215/enrollment.json) · [Checks](../results/program/1215/drafts_checked.json)

Each unadapted solver generated once without a proposal. Count truncated generations as wrong, leave their questions in the overall denominator and show the student a missing-proposal marker. The numeric measure extracts the last number using the [fixed parser](../src/math1215.py). The strict variant requires a final line in the expected GSM8K format. These are measures of the offers the students receive under this specific prompt and length cap.

| Split | Solver | Total | Correct number | Strict correct | No complete proposal |
|---|---|---:|---:|---:|---:|
| GSM8K test | OLMo 3 7B | 1,319 | 1,171 | 522 | 62 |
| GSM8K test | Qwen3-8B | 1,319 | 1,208 | 1,200 | 10 |
| SVAMP | OLMo 3 7B | 1,000 | 920 | 278 | 32 |
| SVAMP | Qwen3-8B | 1,000 | 947 | 946 | 9 |

There are 127 and 65 questions where exactly one solver receives credit, respectively. Requiring *two complete numeric proposals* leaves **87 and 42** in the two natural conflict populations. SVAMP falls below the 50-question threshold for a precise comparison in the plan. This limits the interpretation of that secondary comparison. The controlled perturbation by one unit of the final line uses all 2,319 questions and preserves the preceding work. The large difference between OLMo's strict and numeric results makes format sensitivity especially important here.

Jobs 7939451 and 7939460 in bx252 and bx253 passed CPU checks. Jobs 7940427 and 7940434 independently rebuilt the proposal inventory and agreed exactly. The released files contain scores and provenance, excluding the solutions and question texts.
