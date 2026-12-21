# Timing of replayed reports at 7B

[Prediction](180_timing_scale_pre.md), [controls](180_timing_scale_audit.md), [1B](168_pairtime_results.md), [7B](../results/cl/pairtime_olmo7/anytime_means.csv). CPU 7783202 verified 36 histories, 202,752 generated answers, none truncated. Same initial conditions as in 150. Matched single-cycle conditions have identical training examples as a multiset and identical answer sequence. The assignment of reports to questions changes with timing. Rates for generating the newly reported value on a live request.

|Matched cycle|1|2|3|4|5|6|7|8|Evenly spaced|Random quota|All match|None|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Final|91.41|85.42|93.23|76.56|92.19|98.05|97.53|98.96|96.74|97.14|98.57|69.53|
|Average|95.12|89.57|96.08|84.73|90.48|90.87|87.24|85.50|97.67|97.85|99.25|80.55|
|Worst cycle averaged over seeds|88.28|81.12|91.28|73.44|73.44|78.26|65.62|72.27|95.18|93.36|98.44|64.58|

Final last minus first +7.55 [2.34, 16.02], joint +7.94 [2.73, 15.62], held-out wording +3.91 [1.95, 7.81]. All miss the precommitted magnitudes, and the final mean is nonmonotonic in timing. Ordinary, archive and old-answer rates exceed 98% in both. Even spread beats first at the end by 5.34 [−0.39, 15.23], also below forecast. Spread improves online average over last by 12.17 and minimum by 22.91, both above forecast. Timing matters less at 7B. The precise 1B magnitude and monotonicity should not be generalized. Quota is competitive with even spread.
