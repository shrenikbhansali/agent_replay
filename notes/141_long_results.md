# The cost of ordinary rehearsal across five or six training phases

15 December 21:45 UTC. CPU 7776688 reproduced all 156 histories, stored adapters and probe hashes, early and later comparisons, and 4,758 rows of the service transfer matrices. Each reader first learns cohort A. The 1B OLMo 2 adapter and optimizer continue updating as five CLINC or four BANKING services arrive successively, 192 steps apiece. Same order and reverse order on each of three splits. Means give equal weight to services, two orders within each split, then three splits. In comparisons [min,max] is the range of paired split effects after averaging orders. Reports refer to percentages or percentage point changes. These tests reuse public customer utterances under simulated policies. [Plan](141_long_pre.md) and [verified results](../results/cl/long_olmo1/profile_means.csv).

| History | CLINC D | F | R | J | A J | BANKING D | F | R | J | A J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blank |96.7|80.3|79.1|63.0|76.0|96.0|83.8|67.8|56.8|77.2|
| Unrelated |96.4|40.3|95.0|38.3|76.3|95.5|36.1|91.8|32.7|76.4|
| No rehearsal |77.1|0.8|74.6|0.2|0.1|68.2|1.4|65.5|0.1|0.4|
| A rehearsal only |86.3|55.7|81.7|43.8|82.4|75.9|43.0|70.2|28.8|82.5|
| Sparse actual updates |96.3|55.7|93.8|52.5|76.7|95.4|48.5|90.8|43.6|76.4|
| Mixed actual updates |96.6|93.6|89.2|84.4|78.5|94.6|93.4|85.8|80.9|80.5|
| Generate from A, discard |96.6|78.5|92.6|73.3|77.4|95.4|78.1|91.0|71.6|78.3|
| Generate from incoming model, discard |96.4|77.8|93.0|72.7|78.0|94.9|80.1|90.0|72.5|79.0|
| Generate from A, retain |95.8|86.2|88.2|77.0|76.8|94.4|87.4|86.4|76.8|79.0|
| Generate from incoming model, retain |95.9|84.4|89.0|76.0|77.6|94.2|86.3|86.8|76.2|79.5|
| Word overlap, retain |95.4|82.1|85.4|70.8|75.3|93.6|86.2|85.5|74.5|77.3|
| Random eligible key, retain |95.2|65.8|81.1|52.0|73.5|94.1|66.6|79.8|53.9|75.9|
| Repeat ordinary |96.0|44.5|94.3|41.9|77.3|96.2|41.1|92.0|37.4|75.5|

## What changes when a service arrives?

On the same service just before and just after training on it, Unrelated D rises 64.3 [63.6,65.6] and 61.6 [58.8,64.4], while F **falls** 34.7 [27.3,40.0] and 29.6 [26.9,32.4], respectively. Some loss occurs earlier. Excluding each first arrival, F just before a service's own arrival is 7.0 [6.5,8.2] and 13.4 [11.0,14.8] points below Blank. At the endpoint F deficits vs Blank are 40.0 [25.8,48.8] and 47.7 [40.1,55.7]. The order-specific endpoint F for Unrelated is 39.1 and 41.5 in CLINC, 39.0 and 33.3 in BANKING. D in those four cases ranges from 95.0 to 96.5. No claim of robustness over all possible arrival orders.

## How can rehearsal both help and hurt?

Evaluate just the new services that have already been followed by another. Giving eight of the sixteen rehearsal places to previously learned B logs instead of rehearsing only A raises their endpoint D by 12.4 [11.6,12.9] points in CLINC and 26.3 [25.8,27.3] in BANKING. It reduces F by 17.2 [13.7,22.5] and 10.7 [1.4,22.8]. This reallocation also reduces A rehearsal, and A J is about six points lower. Eliminating rehearsal entirely is disastrous. The result concerns what to spend the same rehearsal budget on. Comparing one non-final service to itself before and after further training, ordinary D declines 1.6 and 1.8 points with shared rehearsal. J declines 2.1 and 9.9. See [before, arrival and final per order](../results/cl/long_olmo1/profile.csv).

## Which changes should be retained?

Four additional practice examples per update. The proposed strategy first queries the A reader on alternate assignments for 192 available requests per incoming service, then generates three live assignments and one mandatory review per request. Keep the practice in the buffer for later stages, where it displaces two out of eight B rehearsal slots. This increases J over Unrelated by 38.7 [32.8,45.1] and 44.1 [34.4,50.6], and over Blank by 14.0 [8.9,18.6] and 20.0 [17.4,21.5]. Both forecasts pass, as do the F and D/A thresholds. The smaller effect attributable to keeping the generated data over discarding them is important. The post-acquisition change of J improves by 4.5 [0.2,6.7] and 6.8 [2.6,9.1] with frozen A, or 4.7 [1.5,8.1] and 5.5 [5.3,5.7] with the incoming model.

Two forecasts fail. Frozen A has **lower** key accuracy than the incoming checkpoint after at least one service without rehearsal of synthetic cases, 76.5 vs 77.1 and 78.9 vs 81.1. Retaining synthetic cases produces 77.4 and 81.3 with the incoming model. An overlapping-word heuristic recognizes only 57.5 and 71.2% of keys but still falls just 6.3 [5.7,7.0] and 2.3 [1.3,2.8] J behind retained practice from A, missing the four-point threshold on BANKING. More costly teacher-based methods are not unambiguously superior. [Teacher audit](../results/cl/long_olmo1/teacher_later_means.csv). [First-stage equality](../results/cl/long_olmo1/initial_checks.csv) holds bit for bit in all 72 planned checks. All 132 A reader comparisons agree on their selected key. There is no supervision from future services. The construction needs all observed data from the arriving service in memory before training.

78 H100, 78 H200, 24,533 seconds charged. Retained A practice uses 2.563M and 2.212M nonpadding training tokens plus 0.944M/0.619M tokens for 11,520/6,912 teacher prompts per history. Unrelated uses 2.235M/1.924M training tokens. The overlap method uses similar student counts as retained A practice and zero additional inference. No teacher at test. [Complete matrix](../results/cl/long_olmo1/matrix.csv), [costs](../results/cl/long_olmo1/cost.csv), [all paired effects](../results/cl/long_olmo1/diff_seed.csv).
