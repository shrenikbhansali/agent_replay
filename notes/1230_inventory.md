# One keyword as the entire training intervention

[Protocol](1230_pre.md) · [Execution check](../results/program/1230/cases.json) · [Independent replay](../results/program/1230/cases_checked.json) · [Constructor](../src/casebank1230.py) · [Tokenizer checks](../src/keyword1230.py)

Two CPU runs 7946768 and 7946772 re-executed both proposals on all 1,482 retained training questions. The proposals replay the historical pass flags, including the 779 unchanged pairs. All 703 distinct double successes admitted the first-choice intervention. The chosen program came from OLMo in 354 cases and Qwen in 349. In each case both `SELECT` and `select` passed, with all remaining bytes identical. A separate assignment placed the uppercase version in 347 of the original OLMo slots and 356 of the original Qwen slots. Solver names are hidden. Training includes both orders twice.

| Tokenizer | CPU job | Upper/lower tokens | Positions changed | Supervised positions |
|---|---|---|---:|---:|
| OLMo 3 7B | 7946839 | 4963 / 1779 | 2,812 | 167,564 |
| Qwen3-8B | 7946888 | 4858 / 1742 | 2,812 | 169,584 |

Swapping the two case variants changes exactly two input tokens. For a fixed presentation, changing the policy changes **only the first supervised token**, including when tokenizing in context. This changes about 1.7% of all supervised positions. The rest of each answer is teacher-forced after that token. Its context and hence its gradients may change.

Both natural proposals begin with the same keyword in the same case in all 305 Spider and 457 BIRD evaluation conflicts. Thus the planned common-keyword subset is the whole SQL conflict population. Any success effect on these comparisons would have to extend beyond choosing an initial keyword's capitalization. All 762 also admit a separate uppercase versus lowercase probe. These are properties of the inputs and scoring checks before running the trained agents.
