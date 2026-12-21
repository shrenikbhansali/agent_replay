# A cache can teach ordinary answers without disabling the tool

15 December, 23:29 UTC. [Plan](162_hits_pre.md), [audit](162_hits_audit.md), [costs](../results/cl/hits_olmo1/cost.csv), [outcomes](../results/cl/hits_olmo1/rates_means.csv). CPU 7777933 verified 33 histories, 14,640 paths through test requests with their own final models and admission snapshots. 16 H100 and 17 H200 jobs totaling 2,213 GPU seconds. In each split 244 distinct onboarding requests produce 3,456 successful demonstrations. The cache makes 3,212 hits possible. The Hit reader's first pass needed one retry in split 11, zero in 23 and 47. These are simulated local offers based on actual training data from [SGD](161_sgd_results.md).

Scores in percent, mean over services per split then mean over splits. Pre and Post assess all four tool states when the service arrives and immediately after onboarding. D, P, E, U, F4 and J assess the final reader on those same questions. D offline, P original, E target field flips, U other field flips, F4 every possible tool result, J also D. Last column changes the template and order. Different natural wording was never directly trained.

| Successful trace replay | Pre | Post | D | P | E | U | F4 | J | Alternate F4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hit log |99.2|97.8|99.9|100|99.9|100|99.8|99.7|84.9|
| Record replay |99.6|99.5|100|100|100|99.7|99.7|99.7|78.7|
| Force agreement |99.9|99.7|100|100|100|99.8|99.8|99.8|89.5|
| Keep initial answer on changed prompts |99.3|0.6|99.8|100|4.1|100|1.9|1.9|54.1|
| Choose a field by probing |99.9|100|100|100|100|100|100|100|82.9|
| Uniform eligible field |99.4|76.1|99.9|99.9|90.3|91.4|84.7|84.6|64.8|
| Known field |99.9|100|100|100|100|100|100|100|82.9|
| No offline practice |99.8|99.9|69.1|100|100|99.8|99.8|68.9|92.7|
| Skip hits |99.9|100|82.2|100|100|99.9|99.9|82.1|87.3|
| Remove first record too |99.7|97.5|100|100|100|99.8|99.6|99.6|81.0|

The primary prediction fails. Final Hit F4 beats both the pre-admission mean and Record replay by tiny margins. A high hit rate alone does not cause the phenomenon, even with a form of direct consolidation that omits the record. Forcing agreement is safe in this experiment. Uniform choices can corrupt training. The Hold comparison supplies 1,580 to 1,638 invalid examples per split. It establishes that wrong training targets can undo plasticity but gives no evidence of damage from truthful caching. On this corpus the next experiment should focus on the effect of ambiguity, distribution shift and the value of executable programs. Do not use this as evidence for a strong causal effect of caching.

