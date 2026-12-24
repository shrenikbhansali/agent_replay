# Four thousand disagreements with one correct choice

24 December 2026 UTC · [Protocol](1224_pre.md) · [Inventory](1224_inventory.md) · [Anonymized solver summary](../results/program/1224/solvers.json) · [Independent reconstruction](../results/program/1224/solvers_checked.json)

The unadapted OLMo 3 7B and Qwen3-8B solvers each made 14,425 choices. They saw the same problems and options without any suggestion. We take the highest logit among the legal digit codes. All prompts fit. Every choice is scored with the original key, including questions with duplicate option text. No answers were discarded.

| Benchmark | OLMo correct | Qwen correct | Both wrong | Only OLMo right | Only Qwen right | Exactly one right |
|---|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | 822 (70.14%) | 975 (83.19%) | 126 | 71 | 224 | 295 |
| CommonsenseQA | 842 (68.96%) | 943 (77.23%) | 166 | 112 | 213 | 325 |
| MMLU-Pro | 3,209 (26.67%) | 4,042 (33.59%) | 6,698 | 1,292 | 2,125 | 3,417 |

The two fixed proposals provide 4,037 conflicts in all. Results will keep the three populations separate. Both the solver and the student can select any of the original options. Offering two digits gives no explanation and does not identify their actual authors.

## A limitation revealed before evaluating the readers

| Benchmark | Best unconstrained first token was a legal digit, OLMo / Qwen | Tied top legal choices, OLMo / Qwen |
|---|---:|---:|
| ARC-Challenge | 97.61 / 93.69% | 12 / 9 |
| CommonsenseQA | 100.00 / 99.92% | 14 / 9 |
| MMLU-Pro | 57.55 / 44.48% | 610 / 242 |

Ties select the first allowed digit in ascending order. On a fixed sample of eight examples per model and dataset, all 48 decisions agreed with unpadded scoring, although logits differed by up to 0.5. This is a spot check and cannot rule out rounding effects on other questions. MMLU-Pro's ten-option problems are a particularly poor match for the one-digit format. These results are constrained diagnostics. They are unsuitable as estimates of general model ability. We will retain all MMLU-Pro cases and examine a more conventional format as a separate experiment.

Batch bx307 used H200 jobs 7944353 and 7944355. Independent CPU jobs 7944354 and 7944356 checked all captured scores. Two more CPU jobs (7944446 and 7944451) agreed on the entire ordered offer inventory. Jobs 7944740 and 7944772 used that actual inventory to check both chat templates and all seven presentations before fitting new readers.
