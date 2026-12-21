# Real exceptions partially restore response to changes

2026-12-15 19:29 UTC. 135 complete. Nested allocation of nondefault assignments among 12,288 examples of current services, full older rehearsal. Three paired split means. The tested grid brackets recovery of both datasets to within five points of Blank at between 256 and 1,024 changes (2.08 to 8.33% of current examples). This is a bracket for the grid and model. It does not imply a threshold for particular seeds, other models or other data. At the highest tested dose (18.75% of current examples) F exceeds Blank in all six pairs. A gain at high doses does not require fixing the review examples.

| New examples with changed labels | CLINC D | F | R | J | BANKING D | F | R | J |
|---|---|---|---|---|---|---|---|---|
| Blank comparison |96.26|79.17|80.14|63.09|95.80|82.26|74.93|62.24|
| 0 |96.13|48.34|94.43|45.87|95.41|37.89|93.39|35.38|
| 4 |96.16|47.20|94.82|44.76|95.80|33.76|93.39|31.45|
| 16 |96.48|53.32|94.14|50.55|96.13|34.83|93.10|32.23|
| 64 |96.39|57.85|93.85|54.30|95.83|45.57|92.15|41.70|
| 256 |95.70|70.35|92.35|64.91|96.09|57.91|92.81|53.94|
| 1,024 |96.16|83.56|90.92|76.53|94.95|81.48|88.31|72.36|
| 2,304 |96.13|90.20|87.47|79.46|94.89|89.88|83.37|75.29|
| 64 confirming only |96.16|49.67|94.11|46.97|95.87|32.75|93.26|30.63|
| 256 confirming only |96.09|51.92|94.30|48.93|95.90|30.99|94.14|29.23|

Forecasts. The 16-change gap to Blank is −25.8 CLINC, −47.4 BANKING, larger than predicted minima. Four changes have slightly worse means than zero, so no strict monotonicity. At 64 changes the gains vs zero are 9.5 and 7.7 points, missing the 15-point prediction. On unexposed topics (minimum 407, 235 requests respectively per split) they are 6.4 [4.7, 9.5] and 3.1 [1.0, 5.5], missing the 6-point requirement on BANKING. On exposed topics the paired gains are 11.7 and 9.4. This is descriptive because which topics appear depends on the counts in the log.

At 256, R and D pass, F beats confirming by +18.4 [13.2,22.3] and +26.9 [21.9,31.4] but is still −8.82 [−19.24,−2.15] and −24.35 [−40.62,−13.57] vs Blank. With 1,024 changes F differences are +4.39 [−2.15,+11.82] and −0.78 [−2.64,+0.39]. J gains are then 13.44 and 10.12. At 2,304 changes R now falls below 85 on BANKING. A J across 0–2,304 varies between 81.41–82.78 and 81.93–84.73. The complete compound forecast fails. Within-split differences can be much tighter than the broad marginal spread on BANKING. Brackets are observed minima and maxima.

CPU 7774412 construction, H100 and H200 24 new jobs each, 5,759 GPU seconds, no failures. CPU 7774631 validated all 48 new histories, three independent units per dataset are split seeds with overlapping questions, no population inference. See logs/cl_135*_commands.txt, results/cl/sparse_olmo1/ (signed codes −64 and −256 indicate confirming), results/cl/allocations.csv.
