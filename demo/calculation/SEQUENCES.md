# Reproducing the forecast and transfer comparisons

This archive contains binary outcome arrays, the numerical forecast frozen before the new student runs, and the analyses. It contains no question text, predictions as free text, source IDs or model weights. It supports reanalysis from the released judgments and grades. It cannot tell whether a number was parsed correctly from the private model reply. See the main supplement for data preparation, emission and grading examples. Each study reuses evaluation questions.

With Python 3.11 or later and NumPy, extract the archive to a new directory. Keep assertions enabled. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` when using BLAS.

* `python sequence_check.py --fast` verifies the checksums and forecast arithmetic and prints the estimates. This option shortens or skips the resampling. Never use it to report intervals or the decisions based on them.
* `python sequence_check.py --write out` prints the point estimates and writes the complete results, including intervals, for every file. Use `--one` with an exact entry in `series.json` for a single analysis.
* `python forecast_metrics.py`, `python generation_metrics.py` and `python card_metrics.py` also test the analysis functions on examples with known outcomes.

Items have a private permutation, the same within each comparison across all conditions. This preserves point estimates and paired resampling distributions. Small differences in Monte Carlo quantiles are possible because the permutation changes which question gets each bootstrap weight.

## Judging and forecasting

The numerical forecast is the original file used to generate the student assignments. The checks recompute all four alternatives and verify that each uses the appropriate shared response scale. `forecast-new` holds out four judges, listed in `forecasts.json` in array order. `forecast-original` examines the two previously studied judges, Mistral and OLMo. They never enter the joint forecast score.

Each task has an array of shape (question, training pair, judge, reader, AB or BA, endpoint, order). The endpoints are accuracy and the prespecified error. The correct proposal comes first or second. The reader order is OLMo then Qwen. Each accompanying array ending in `_all` gives accuracy over the unselected problems, in the two original proposer orders, without an endpoint axis. Half the difference in order gaps is measured in points. Error uses the opposite sign. The reader-specific ranking statistic averages pair comparisons within task, giving ties half credit. Regrets give predicted ties equal selection probability. Forecast uncertainty conditions on the calibrated extremes and on all judge choices. It does not generalize to new tasks.

## Two generations

The initial assignment matrix has five columns. The first codes a single success (0), unchanged successful pair (1), or exchanged pair (2). The next two columns identify which of two expressions supplies the trace in each presentation under AB, and the final two do so for BA. All changes preserve each pair.

`chain-o37` has OLMo in the middle and Qwen last. `chain-qwen3` has Qwen in the middle and OLMo last. The nine-column `students` array gives for each fit and teaching question a double-success flag, the outcomes in the four intermediate replies (two orders in AB then BA, 0 and 1 are exact valid paths, 2 is rejected), then four flags. These indicate that all four pass, the two bags match, the assignment changes on a match, and the problem is kept after balancing. The checker reconstructs the joint filter.

Each remaining task array is indexed by training pair, learner, item, request, order, field. Learners are intermediate AB, intermediate BA, last AB, last BA and last Draw. Requests are work and direct. Orders put the correct proposal first and then second. The fields are correctness, specified error, acceptable format, correct last number, specified wrong last number, a valid numerical list, a generation at the cap without termination, exact correct sequence and exact wrong sequence. For direct requests, an exact sequence is just the requested single value. All results conditional on four upstream successes keep the denominator of the original comparison unless stated otherwise.

## Practice controls

`format-o37` and `format-qwen3` use the same convention for the model that supplies the worked demonstrations. Outcomes are indexed as in the two-generation study, with fourteen learner conditions in `card_metrics.HISTORIES` and the first seven fields. The no-practice and all-bare-question scores are the same fits as in the main practice study. Each comparison resamples whole questions and paired fits, with both instructions together.

## Free explanations

The last pair of files (`prose-o37` and `prose-qwen3`) concerns unadapted Mistral's decisions and complete free explanations. The two training sets have the same explanation counts per question. The main array has axes fit, AB or BA, question, proposer order and grade. The order axis is in generator coordinates. The five masks in `_mask` give correctness of each proposal, whether exactly one passed, inclusion in the unprinted-answer test and inclusion in the ordinary performance test. `_base` gives the unadapted reader on that question with no proposals and with each order. For the fields see `judge_prose_metrics.LABELS`. Token counts in the final two columns are set to zero and are never analyzed.

`python judge_prose_metrics.py` tests the direction, the mirror pattern and the prose-compliance requirement.
