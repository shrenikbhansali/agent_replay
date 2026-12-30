# What would make the training paper outstanding?

**29 December 2026, ICE time** · [Decision and research plan](../../../PAPER_V4_OUTSTANDING.md) · [Claude Opus 5.5 High](claude.md) · [Codex GPT-6.3 Astra xhigh](codex.md) · [Earlier comparisons](../comparison/README.md)

## What we asked

Two separate strategy sessions considered [the expanded training manuscript D](../extensions/training/anonymous.pdf). Each received the same [role](ROLE.md), [assignment](REQUEST.md), full paper text, first eight page images and [additional evidence](CONTEXT.md), plus its own earlier first read and four-way comparison. Neither saw the other response. We replaced the reviewer instructions, disabled research tools and checked each saved memo against its returned message. The [manifest](manifest.json) records the input hashes, requested model and effort, PDF and answer hashes. These are informed research proposals. The [blind recommendations](../VERSIONS.md) stand.

Both would restore the inference intervention with the symmetric control. Both prefer testing how a real collection process creates an error, then predicting and preventing it. Claude leads with choices among valid targets. Codex leads with filtering when only one target passes. Both propose a quantitative account of branching and decoding if ordinary exposure is too weak. Their proposed experiments overlap work already completed. The [two-stage study](../../../paper/relay/README.md) already includes the four display conditions. The important new test uses independent, unselected collections and measures ordinary accuracy.

## Checks made after the advice

These exploratory calculations use earlier fits. No fresh test set or model training. The advisers did not see the new calculations. All rates below describe the stated populations. Repeated tasks, orders, families and seeds do not give independent replications.

### Can the program result stand on cases without copies?

[Training experiment](../../../paper/branch/evidence.tex) · [Grader and text checks](../../../src/v4/report_names.py) · [Matching convention](../../../src/v4/cross_metrics.py)

For each problem, family and seed, count how many of the four assisted outputs under FIRST (two histories × two displays) match either proposal after stripping exterior whitespace and excluding empty or missing queries. A paired error additionally requires both solo successes, opposite failures in the predicted displays and success in the other displays. The mirror reverses the direction.

| Exact matches among four | Opportunities | Paired errors | Mirror |
|---:|---:|---:|---:|
| 4 | 5,431 | 984 | 0 |
| 3 | 218 | 38 | 0 |
| 2 | 61 | 12 | 0 |
| 1 | 26 | 0 | 0 |
| 0 | 6 | 0 | 0 |

The six cases with no match give a descriptive half-difference in order gaps of +8.3 points, driven by a single nonzero comparison. Two panels have no such cases. Conditioning on the four responses selects on the intervention. This sample cannot answer the generalization question. In the broader 1,034 paired errors, 998 reproduce both wrong answers, of which 984 also reproduce both right answers. As a check, compare every unordered pair of the three symmetric fits. Opposite errors in **either** orientation with both solo successes occur in 16/5,742 comparisons. The same fit participates twice. This descriptive reference uses different seeds and lacks an assigned direction.

### What does the inference demonstration add?

[Exchange protocol](../../../prereg/v4_decode_exchange.md) · [Event definitions](../../../src/v4/exchange_quality.py) · [Symmetric protocol](../../../prereg/v4_redirection.md)

Here the unit changes to a single fitted writer answering in both displays under OPPOSED. The proposal token sequences define the first difference j before generation. Copies here are exact terminated token sequences. Split the 7,002 unequal-grade pairs by the two free replies before intervention.

| Exact proposal copies | Pairs | Grades traded at j−1 | At j | At j+1 |
|---|---:|---:|---:|---:|
| Two | 6,703 | 0 | 6,629 | 330 |
| One | 249 | 1 | 227 | 26 |
| Neither | 50 | 1 | 49 | 1 |
| All | 7,002 | 2 | 6,905 | 357 |

Thus **276/299** outside the two-copy group comprises **227/249** and **49/50**. Even the last group could contain near copies. This conditional test differs from the FIRST comparison above. With different tokens available at both positions, j and j+1 yield 5,424 and 355 exchanges among 5,496. Rerunning or replaying the original token gives zero exchanges. On 2,221 shared exact-copy disagreements the j counts are 2,196 opposed and 2,202 symmetric. At j+1 they are 115 and 87. Five of six panels meet the ±5 point comparison criterion at j. OLMo on APPS has a lower limit of −6.69. These are paired comparisons conditional on both fits showing the behavior. Symmetric observations can recur.

### Does filtering leave a directional signal?

[Assignment schema](../../../demo/calculation/CHANNELS.md) · [Earlier checks](../relay/AFTER_REVIEW.md) · [Reported channel test](../../../paper/relay/hybrid.tex)

In the separate two-generation arithmetic study, AB and BA denote the **upstream letter order**. A teacher later sees a calculation pair and supplies a verified trace to a student of the other family. Among 768 single-success questions × two teacher families × three fits, preserve the same display coin in both histories. Count +1 when only AB passes with the success first or only BA passes with it last. Count −1 for the converse. Among 1,370 changes before batch trimming, **1,248 align and 122 oppose**, a net 1,126 over 4,608 paired attempts. OLMo contributes 652 versus 53 and Qwen 596 versus 69. Equivalently AB has 1,667 first and 929 last acceptances, BA 1,154 and 1,542. Their signed counts differ by 738 − (−388) = 1,126. These histories came from a deliberately selected judge. The two acceptance rates do not identify a typical collector's behavior.

### Does removing the strongest association prevent the most mistakes?

Hold the verified replies and retained examples within each history fixed. Redraw the student's display independently on the indicated rows. Compare each fit to retaining all displays, on the **same conflict question, instruction, history and display**. Weight the two teaching directions, three fits, two letterings, three tasks and two test orders equally, with equal problem weights inside each task. A recovered response was wrong before, a lost one was right before. The denominator includes unchanged responses. The last column averages signed half-differences between the two histories' order gaps as in the [original analysis](../../../paper/relay/impact.tex).

| Redrawn rows | Recovered, % | Lost, % | Accuracy, % | Net, pp | Signed sensitivity, pp |
|---|---:|---:|---:|---:|---:|
| None | — | — | 46.18 | — | +28.5 |
| Ties only | 10.08 | 10.01 | 46.25 | +0.07 | +6.0 |
| Singles only | 6.69 | 5.34 | 47.52 | +1.34 | +20.3 |
| Both | 10.89 | 11.30 | 45.77 | −0.40 | −0.6 |

Figures use unrounded values. The signed average for both is distinct from taking magnitudes within fits (4.37 pp) or the mean absolute gap of individual students (5.80 pp). A small average can hide opposite signs.

The change from redrawing singles is +1.34 pp with ties left alone and −0.48 pp with ties already redrawn. The difference of differences is **−1.82 pp**. Both this interaction and the gain from singles alone have their respective signs in all six task-by-teacher averages. We chose this comparison after seeing the earlier results.

| Teaching direction | GSM8K | SVAMP | TabMWP |
|---|---:|---:|---:|
| OLMo → Qwen, singles only minus none, pp | +2.33 | +0.60 | +1.78 |
| Qwen → OLMo, same comparison | +0.64 | +0.87 | +1.83 |

This gain occurs in 15/18 task-by-teacher-by-seed cells after averaging the two lettering histories. The six fitted pairs recur across tasks. There is an important boundary. On the same tasks asking only for the answer, the OLMo → Qwen changes are −0.03, −1.75 and −0.57 pp. Across both directions redrawing both then gives 41.85% versus 41.54% for singles only. On the separate constructed one-operation sets (ASDiv, SingleOp and SVAMP), work accuracy is 84.10%, 86.03%, 87.82% and 85.61% in table order. Direct accuracy is 95.95%, 97.75%, 97.51% and 97.77%. All use the same students. These checks motivate a prospective test. No superiority claim follows on a full workload.

### How much can the released lists tell us?

[Eligibility and source digest](../../../results/v4/wild/sample.json) · [Selection code](../../../src/v4/wild_bank.py)

The 2,048 retained GenSelect training lists already require that the selected solution pass. Among 1,054 pairs with one pass, the pass is first 535 times and last 519 times. On 241 longer lists with one pass the counts are 89 and 62, with the remaining successes in interior positions. All 753 ties have at least three candidates. On ties, 63.35% of first slots pass versus 51.39% of last slots. Place the first slot at +1 and the last at −1, scoring interior slots linearly. The recorded choice averages +0.286 versus +0.057 under uniform sampling among passes on those same lists. When the earliest passer is shorter than the latest by character count, the earliest wins 215/378 times. When longer, it wins 215/375. This rough split leaves quality, style and source confounding open. A teacher who passes selectively can affect which lists we observe. The retained bank alone cannot recover rejected attempts or establish random ordering.

## Reproduction

From the root, run `OPENBLAS_NUM_THREADS=1 python3 reviews/v4/outstanding/audit.py` for the exchange and teaching checks from tracked inputs. On ICE, add `PYTHONPATH=src` to the environment and `--runs --bank .bench/oral/wild/sample.json` to include the FIRST outputs and released-list diagnostics. The latter use private local run records and the hash-checked training sample. Only [aggregate outputs](observations.json) are saved here. The prompt arrays follow the table order and list OLMo teaching first, then Qwen. Within directions the primary tasks are GSM8K, SVAMP and TabMWP, and the constructed sets are ASDiv, SingleOp and SVAMP.
