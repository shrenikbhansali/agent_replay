# Uniform practice at comparable update cost

20 December 2026 · [Design](567_pre.md) · [Accounting code](../src/expense569.py) · [Total](../results/program/569/olmo7/bank1/I/UGENVJ/summary.csv) · [By stage](../results/program/569/olmo7/bank1/I/UGENVJ/stages.csv) · [By domain and age](../results/program/569/olmo7/bank1/I/UGENVJ/practices.csv) · [Overlap](../results/program/569/olmo7/bank1/I/UGENVJ/overlap.csv) · [Verification](../results/program/569/olmo7/bank1/I/UGENVJ/audit.json). CPU job 7848202. No deployment outcomes enter the cost audit.

One OLMo 2 7B Instruct interleaved stream on H200s, six releases. Each slot contributes two training presentations. A unique slot within a release counts at most once per release. A unique command across releases is an episode and step identifier, even if the same text occurs in several episodes. The old quota is 25% except for N. Memory and the old command reservoir are unchanged.

| Practice | Slots | Unique within releases | Unique across releases | Steps | Training seconds | Scoring seconds | Total update seconds | Estimated required seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U uniform | 2,304 | 2,304 | 2,154 | 288 | 445 | 1,012 | 1,464 | 958 |
| G joint | 2,304 | 2,304 | 2,143 | 288 | 446 | 994 | 1,447 | 1,447 |
| E model error | 2,304 | 2,304 | 2,145 | 288 | 446 | 1,006 | 1,459 | 1,459 |
| N fresh only in weights | 2,304 | 2,304 | 2,304 | 288 | 445 | 1,009 | 1,462 | 957 |
| V twice uniform | 4,608 | 4,608 | 4,100 | 576 | 894 | 508 | 1,408 | 1,408 |
| J three times uniform | 6,912 | 6,758 | 5,746 | 864 | 1,366 | <1 | 1,369 | 1,369 |

The measured update time for V is 2.7% below G. For J it is 5.4% below G. In all six releases V includes every U selection, and J includes every V selection. J runs out of unique commands in some strata, repeating 154 slots within releases. V retains the post-training model-dependent procedure fit. J also changes the procedure fit. It would be inappropriate to attribute the J comparison to rehearsal quantity alone.

The U and N implementations made an extra pre-update scoring pass for diagnostics. Their estimates deduct half of scoring time. G needs both sweeps. On that accounting G costs 51% more than U. This estimate assumes similar pre-update and post-update cost. The extra sweep was executed and remains included in all accounting for cluster time. The reported comparison excludes initial training, collection, independent verification, deployment and scheduler wait. Training prompt lengths and step counts are logged separately. Use both rollout cost and the cost of acquiring experience before making any end-to-end efficiency claim.
