# Exact retrospective feedback did not pay for the learning period

16 December. [Pre-implementation forecast](218_feedback_pre.md) · [standalone learner](../src/receipt_policy.py) · [batch evaluator](../src/cl_receipt.py) · [kernel](../src/cl_receipt.cpp) · [7B](../results/cl/visits/receipts/olmo7/mean.csv) · [1B](../results/cl/visits/receipts/olmo1/mean.csv). CPU 7790375 (Slurm time reduced to 14 minutes) and 7790393. Verified every program's cost for separately simulated receipt transcripts, recovery of each setting, direct inversion vs online ridge recursion, cumulative bounds, and the fixed centered baseline from [217](217_results.md).

With no profile list, no drift and the attention-only models after Shuffle, expect the following numbers of rejected calls per 64. Exact expectations over the randomized expert choices are averaged over the same 32 schedules, eight arrival orders, six seeds and two histories.

|Rule|7B|1B|
|---|---:|---:|
|Uniform feasible ordering|7.899|7.899|
|Popularity from earlier confirmations|8.214|8.214|
|Centered after secretly moving the model scores to other names|8.280|7.937|
|Fixed centered|2.810|3.334|
|Standardized field effects|2.733|3.158|
|Uniform mixture of eight programs|4.465|4.842|
|Exponential weighting per service|3.180|3.646|
|Shared weights across services|2.994|3.413|
|Per-service weighted vote|2.945|3.407|
|Best of eight programs in hindsight per stream|2.673|3.067|

The primary prediction fails on every split at each size. 7B saves 5.035 against popularity and ends within 0.507 of the best single program in hindsight, yet costs 0.370 **more** than centering. The first ten visits cost 3.441 per visit against 2.800. The last ten still cost 2.919 against 2.819. Even a retrospective per-stream oracle choosing a single member of this library saves an average 0.137, smaller than the predicted 0.15. This is evidence that the initial choice and the strength of a static reconstruction rule matter. It says little about a learner exposed to longer streams, other prior weights or a larger library. The system is limited to recombining our programs. Claiming general-purpose autonomous improvement would be unsupported.

We used an exponential kernel with squared distance divided by service dimension after row and column centering. The ridge learner starts at identity divided by the square root of service dimension d and uses penalty d. The last program adds log previous field counts plus one to the sum of standardized marginal effects. All rates with changes to preferences and other stages are in the linked tables. The permutation control moves scores by a fixed derangement per seed. It is an adverse pairing of identities. It may perform worse than independence.

H100 7790157 failed on the same host as 7789946 before any training. Repeated unchanged on H200 7790468. Updated the [remaining H100 exclusions](../logs/cl_backfill_1136.txt) from the first shortened batch. The later submissions already excluded that host.
