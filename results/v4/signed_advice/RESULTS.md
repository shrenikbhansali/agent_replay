# Which wrong answers survive verification?

**Completed 1 January 2027 UTC** · [Launch record](README.md) · [Aggregate estimates](readout.json) · [Paper decision](../../../reviews/v4/ceiling/README.md)

All 440 student fits finished. The queue reports 1,053 completed units including evaluation and grading. The study found that preserving advice from successful interactions changed which wrong answers students computed. **We did not confirm the proposed transfer claim.** The original interface yielded too few usable comparisons. Students also failed a prediction that they would learn to go against systematically bad advice.

## What we measured

Each GSM8K training problem has one correct calculation. A teacher sees a randomized suggestion and selects a calculation. We train on the successes. Keep preserves the suggestion. Fair randomly reassigns it to be helpful on half the same examples. Remove omits it. Students learn the same correct target traces within each comparison. The [protocol](../../../prereg/v4_signed_advice.md) gives the other controls.

Sensitivity S is the probability of computing the specific wrong number when advice is misleading minus its probability when advice is helpful. A positive change means greater sensitivity. A negative change can mean *less* susceptibility even when the student still tends to follow advice. Numerical answers are absent as literals in the selected conflicts. Effects are in percentage points. Invalid outputs count in denominators.

## The planned evidence

The columns show Keep minus Fair sensitivity. Development reuses 924 problems with five new training seeds. Transfer uses 20 paired seeds and weights word problems, tables and math equally. Brackets give two-sided 98.75% intervals from paired resampling of questions and training seeds. [Frozen predictions](../../../prereg/v4_signed_forecast.md) used a single positive calibration.

| Teacher | Student | Reused development | Transfer prediction | Observed transfer |
|---|---|---:|---:|---:|
| OLMo 3.1 32B | Qwen3-8B | +16.42 | +13.31 | +12.90 [2.37, 24.86] |
| OLMo 3.1 32B | OLMo 3 7B | +13.21 | +14.12 | +12.90 [1.65, 27.65] |
| Mistral Small 24B | Qwen3-8B | −2.65 | −5.58 | −4.94 [−10.99, −0.53] |
| Mistral Small 24B | OLMo 3 7B | −2.16 | −5.92 | −0.82 [−2.99, 0.92] |

Only **26 of 10,529** questions qualified. Two word problems, 23 tables and one MATH item fell well short of the 50 per stratum minimum. A single MATH question carries one third of the estimate. All four point estimates have the predicted sign, but one interval includes zero and one absolute prediction error exceeds four points. Resampling cannot compensate for missing coverage. [Bank](bank.json) · [Study design](../../../prereg/v4_signed_bank.md)

The [equal acceptance replay](../../../prereg/v4_same_acceptance.md) fixes both teachers' probability of passing on every included display, couples acceptance draws and fixes all accepted targets. Only the letter endorsed in the training prompt can differ. The two resulting histories still have different rates of helpful endorsements, 59.97% and 39.35%. On the original 26 cases the OLMo-derived minus Mistral-derived effect on S was +9.17 [1.09, 20.91] for Qwen and +2.36 [−0.11, 6.78] for OLMo, with 97.5% intervals. These teachers need only have equal acceptance probabilities **within the selected displays**.

## Exploratory evidence from the first complete calculator line

[Changing the termination rule](../../../prereg/v4_advice_line.md) on the same archived generations yielded [526 conflicts](lines.json) including the original 26. There were 125 ASDiv, 58 MultiArith, 315 TabMWP and 28 MATH questions. This analysis followed inspection of the coverage failure. MATH still misses the minimum. The two panels below overlap and neither is confirmatory.

| Student | Contrast in S | All 526 with adjusted interval | Additional 500 only |
|---|---|---:|---:|
| Qwen | OLMo Keep − Fair | +13.45 [9.76, 17.72] | +13.57 |
| OLMo | OLMo Keep − Fair | +13.35 [9.42, 17.93] | +13.56 |
| Qwen | Mistral Keep − Fair | −2.61 [−3.94, −1.60] | −2.58 |
| OLMo | Mistral Keep − Fair | −1.95 [−2.98, −1.09] | −1.98 |
| Qwen | Matched OLMo − Mistral | +4.86 [3.35, 6.61] | +4.81 |
| OLMo | Matched OLMo − Mistral | +4.45 [2.74, 6.67] | +4.54 |

**The matched result is the clearest comparison.** Every one of ten paired seeds in each family and all four task means had the same sign. The descriptive forecasts of +13.36 and +14.17 substantially overshot the observed gaps. The sensitivity contrast persisted for complete wrong traces (+4.14 and +3.83) and a paraphrase (+4.27 and +4.13). This design does not eliminate cue reliability as an explanation.

| Matched accuracy difference on all 526 | Misleading | Helpful | No advice | 50/50 advice |
|---|---:|---:|---:|---:|
| Qwen | −5.10 | +4.74 | +0.66 | −0.18 |
| OLMo | −3.79 | +4.16 | +0.34 | +0.18 |

A balanced average obscures a trade-off. These are descriptive means on conflicts under scripted advice. We have no equivalence test for the balanced scores and no evidence from these averages for net harm on ordinary traffic.

**What changed in training?** Against Remove on the same ten seeds, OLMo Keep changed S by −0.85 [−5.29, 3.72] and −1.78 [−5.77, 1.88]. Fair changed S by −14.50 and −15.15. A large Keep versus Fair effect can arise when exposure to uninformative advice teaches students to discount it. Remove changes the training interface too. Neither comparison alone identifies a mechanism.

| Controlled S on the same 960 training questions | 10% helpful | 30% | 50% | 70% | 90% | Neutral mention | Remove |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 1.00 | 1.72 | 3.55 | 9.71 | 27.81 | 8.83 | 12.57 |
| OLMo | 0.66 | 1.34 | 3.15 | 11.95 | 32.37 | 11.53 | 16.25 |

Even with 90% misleading advice in training, the mean S stayed positive. This contradicts the predicted behavioral reversal. The large response at 90% helpful advice also shows that susceptibility can exceed the Remove baseline. The controlled histories differ from the teachers' naturally retained histories in support and construction.

## Does it matter elsewhere?

* On [1,024 unconditioned problems](adviser_change.json), the larger adviser improved direct execution by 0.78 points, below the two-point requirement. All four student interactions had absolute magnitudes below 0.31 points with adjusted intervals spanning zero. The better fixed proposal beat both advisers.
* On the [519 tables](../../../prereg/v4_advice_tables.md) where a verbal rule changes the answer, all four adjusted intervals included zero. With the correct rule supplied, the trained students achieved only 7–16% strict accuracy. The test cannot distinguish failed transfer from inability to perform the task in that interface. See the [base model checks](README.md#what-the-table-baselines-show) for the separate formatting issue.

## Reproduction

The [extractor](readout.py) reads the completed ICE reports, checks the source hashes of the two main summaries, and emits rounded aggregate estimates and SHA-256 digests. Run `python3 results/v4/signed_advice/readout.py` from the project root with the private graded reports present. [readout.json](readout.json) includes by-task and by-seed estimates for the line contrasts. The original [offline check](check.py) verifies the enrollment and coverage evidence separately. No raw completions or model weights are included.

## Retrospective check on the choice of metric

The reliability asymmetry is visible in **accuracy** too. Subtract accuracy with misleading advice from accuracy with helpful advice in each controlled arm on all 526 first-line conflicts. A model that systematically chooses the opposite calculation would be more accurate with misleading advice, giving a negative difference.

| Student | 10% reliable in training | Remove | 90% reliable in training |
|---|---:|---:|---:|
| Qwen | +2.66 | +27.20 | +48.82 |
| OLMo | +1.23 | +28.67 | +49.14 |

This check uses the same responses. For each arm take `good_correct − bad_correct` in `line/{student}-common/all_lines/absolute` in [the readout](readout.json). Moving from Remove to either extreme changes the accuracy gap by roughly 20–27 points. That makes a simple explanation plausible. A model that already favors the user's advice could move a similar distance in either direction in one epoch, yet still show little evidence of doing the opposite. Testing a persistent asymmetry requires longer training and measures of what the model learned on the training examples themselves.
