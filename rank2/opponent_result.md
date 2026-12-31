# Transfer and reporting on WMT22

Both prespecified tests failed. Changing from exhaustive pair accuracy to direct full-pool evaluation chose exactly the same metric on all three language directions. Moving the printed budgets lowered the largest worst-case loss bound, but no three-column rule certified any decision at an unprinted budget within 0.1 percentage point. Simple interpolation chose the right metric in every case.

[Study protocol](../prereg/rank2_opponent_trial.md) · [eligibility](evidence/opponent_enroll.json) · [history](../prereg/rank2_opponent_history.json) · [short reports and predictions](../prereg/rank2_opponent_reports.json) · [complete results](evidence/opponent_assess.json) · [independent verification](evidence/check_opponent.json).

The unit is one source segment in one direction. The three deployment panels contain 13, 15 and 14 machine translations per source. The six submitted quality estimation metrics score them without a reference. The outcome is a zero in the archived human MQM field, indicating no weighted error. Each segment gets the same weight within its direction and each direction gets equal weight for mean transfer. We built a selection experiment from archived scores. It is distinct from the [official WMT task](https://aclanthology.org/2022.wmt-1.2/).

## Another segment can matter more than another comparison

Across 2,546 historical segments in 201 linked components, the mixed-grade pair comparison used all 1,958 mixed segments. The same 164,484 machine–segment–metric scores suffice to evaluate the other choices. For each language direction, UniTE-src wins by whole-grid AUC, uniform best of two, four, eight and full-pool selection. Thus the signed gain and disagreement on any new document are both exactly zero for the two primary policies. The samples are large enough to see that the locked actions coincide. This experiment provides no power to resolve what would happen when they differ.

On 1,958 separate assessment segments in 195 components, one metric leads at every budget from two up in each direction. The leader agrees with the historical selection for English to German. For English to Russian and Chinese to English it is now COMETKiwi, leading UniTE-src by 2.46 and 1.49 percentage points at the full pool. The approximate simultaneous 95% half-width for differences across all directions, metrics and budgets is 7.34 points. The lead on the assessed segments need not transfer again.

On the fifteen two-metric fields, the mean gain from changing the historical selection objective is 0.106 points, paired 95% interval [0.012,0.199]. This is secondary. All 15 fields share the same resampled components. No general improvement of at least one point follows from these observations.

## How far a short report can take us

Three reported budgets for each of six metrics. The reader also knows the exact frequency of passes. All numbers except the singletons are rounded to two decimals in percent. The designs are chosen using only the panel widths. The reader receives each table separately, with the columns of competing designs unavailable.

| Table | Guaranteed within 0.1 pp | Largest bound in pp | Largest observed loss in pp |
|---|---:|---:|---:|
| Powers 2, 4, 8 | 9/39 | 64.36 | 0 |
| Even grid including endpoints | 9/39 | 15.62 | 0 |
| 2, 4 and full pool | 9/39 | 22.86 | 0 |
| Designed grid | 9/39 | 11.02 | 0 |
| Two alone | 3/39 | 100 | 7.79 |

The designed columns are 2/6/12, 2/7/14 and 2/6/13 respectively. Bounds are for worst compatible loss of the deterministic choice based on outer intervals. Neither linear nor log-linear interpolation lost anything, even using the constant extension from two alone. The two-only failure of the minimax rule is especially instructive. On Chinese to English at 14, the worst loss bound is 100 points. The lexical tie rule prescribed for the comparison chooses COMET-QE at this vacuous bound. The winner at two, COMETKiwi, would have been optimal. Ties among worst-case guarantees can obscure a useful empirical signal. In practice, leave such choices unresolved and measure the desired budget. A reporting certificate does not justify using an arbitrary tie rule as a predictor.

## Reproduction

Jobs 8149487, 8149502, 8149514 and 8149525 ran sequentially under the CPU wrapper. The remotely verified protocol is be9e2396, with the historical and prospective locks at 53dc0b49 and bb7d5735. Keep the earlier historical and exposure choices fixed. Use the archived metadata sequence in the [enrollment note](../prereg/rank2_opponent_enroll.md). In a fresh private environment run rank2.opponent with history, reports and assess, promoting each aggregate to its respective path between stages. The independent implementation is rank2.check_opponent. It reconstructed the historical decisions and outcomes, all 252 exact curve cells, the shared bootstrap, and all 15 report proofs and recommendations. Raw ratings, translations and per-item choices are excluded. The printed reports alone suffice to recompute each interval with rank2.reader.
