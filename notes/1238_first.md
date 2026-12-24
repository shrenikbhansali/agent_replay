# Are the SQL ties accidental matches on one database?

[Protocol](1238_pre.md) · [Full comparison](../results/program/1238/first.json) · [Training checks](../results/program/1238/train_initial.json) · [Spider](../results/program/1238/spider_first.json) · [BIRD](../results/program/1238/bird_first.json)

Study 1238, first training seed only. A pass now requires the program to match the reference on the released database **and** two disposable variants. We remove rows only from eligible leaf tables in the declared foreign-key graph, using independent 20% and 50% masks. The original data, training targets, order of the proposals and students' predictions are all fixed. The masks can be uninformative for some queries, so we also report questions whose reference result actually changed.

## Training

Of 703 distinct verified ties in the 58 training databases, **693** still pass with both members, nine retain one winner and one loses both. In 241 of these ties a reference answer changed. Both programs still pass on 233, one on seven and neither on one. All 220 identical pairs pass on all variants. Of the 559 sole winners, 547 pass all three checks. In total the reference result changed on 478 of 1,482 questions. This directly measures the reliability of the labels used for training. We did not retrain with revised labels.

## Evaluation

The perturbations touch 1,019 of 1,034 Spider problems and all 1,534 BIRD problems. They change 364 and 727 reference results respectively. The same winning proposal survives in 298 of 305 original Spider conflicts and 441 of 457 BIRD conflicts. On each task two originally successful pairs become conflicts. Eighteen BIRD references were ungraded on the original database. No new reference failures occurred on originally gradable questions.

Each entry is half the difference between First and Last in the accuracy advantage of presenting the winning proposal first. Units are percentage points. The brackets use 10,000 paired database draws. The last column restricts to surviving conflicts in which the reference output changes. Keep the sample sizes in mind, especially the eleven BIRD databases.

| Task | Reader | Original | Original conflicts, rescored | Same winner survives [95%] | All new conflicts | Changed reference [95%] |
|---|---|---:|---:|---:|---:|---:|
| Spider | OLMo 3 7B | 40.49 | 39.84 | 40.77 [32.99, 47.78] | 40.83 | 44.58 [37.73, 51.69] |
| Spider | Qwen3-8B | 22.95 | 21.97 | 22.48 [16.49, 26.62] | 22.83 | 27.92 [18.22, 36.36] |
| BIRD | OLMo 3 7B | 47.16 | 45.51 | 47.17 [40.16, 52.96] | 47.07 | 51.97 [46.01, 57.45] |
| BIRD | Qwen3-8B | 21.44 | 20.79 | 21.54 [16.04, 26.02] | 21.67 | 23.60 [16.96, 29.49] |

Surviving conflicts with a changed reference number 120 on Spider and 178 on BIRD. Accidental single-instance matches offer a poor explanation for the large observed effects. The masks cannot establish semantic equivalence. They can break implicit constraints or change how ties in an ordered result resolve. These are custom stress tests. The [official Spider test suite](https://github.com/taoyds/test-suite-sql-eval) uses different instances and scoring. The three-seed criterion remains open.

Independent recomputation ran in 7951071 after report job 7950991. Each dataset was also generated and reproduced in separate CPU allocations before that comparison.
