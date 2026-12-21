# Does replay context change what an enterprise agent can retrieve?

20 December 2026 · [Primary test plan](701_pre.md) · [Metrics](705_pre.md) · [Simple controls](705_baselines.md) · [7B paired estimates](../results/program/705/7/AM/effects.csv) · [1B paired estimates](../results/program/705/1/AM/effects.csv)

Refreshing the surrounding list modestly improves earlier-request retrieval in an adaptation of [EvoHarnessBench](https://arxiv.org/pdf/2609.04280). On incoming requests the main change appears small. This is a test of the transfer of an experimentally isolated effect, with a new objective of selecting a set of methods. No external tool runs and no official evaluation prompts are involved.

## Method

Use all 194 enterprise tool adaptation requests in eight domains and two non-overlapping folds per domain. A fit trains on one half and evaluates on the other. Every arrival updates the same adapter in that history, while each domain and fold initializes independently. The scoring data never enter the history they evaluate. At each update train on all candidate relevance labels for newly received requests, with past requests rehearsed from the allowed training fold. In **A** the old request includes its original roster. In **M** the roster is updated at every rehearsal. Both label exactly the same pairs with the same targets and evaluate on the entire currently available roster. The target is the distinct set of tools in one supplied reference. There may be other valid ways to finish a task.

Each 7B arm makes 57,516 labeled relevance decisions in 762 optimizer steps. The logical number of training token positions changes from 26,898,596 to 29,136,210. The attention mask shares prompt positions across candidates while keeping their labels out of each other's context. Physical training positions change from 1,007,798 to 1,055,566, an increase of about 4.7%. Scoring uses 662,026 packed positions in either arm. [Detailed budget](../results/program/705/7/AM/fees.csv) · [Branching checks](../src/pack702.py)

## Results

All scores are percentages with equal domain weight. On the 161 requests from a stage preceding the final one, the primary result is **+1.66 percentage points** of final Recall@10 for M minus A at 7B. A paired domain bootstrap gives [0.42, 2.91]. With equal request weight this is +1.52 points. Dropping one domain at a time gives +1.23 to +2.09. At 1B the estimate is +0.74 [−0.48, 1.87]. These intervals are conditional on eight domains, the fixed split and one optimizer seed.

| Eligible population | Model | Arm | Recall@10 | Complete@10 | Complete@16 |
|---|---|---|---:|---:|---:|
| Earlier at end | 7B | A | 70.35 | 19.18 | 38.12 |
| Earlier at end | 7B | M | 72.01 | 20.76 | 41.34 |
| Earlier at end | 1B | A | 63.16 | 13.26 | 25.57 |
| Earlier at end | 1B | M | 63.90 | 14.97 | 26.68 |
| Incoming after first | 7B | A | 73.89 | 26.43 | 56.60 |
| Incoming after first | 7B | M | 74.56 | 26.43 | 55.98 |
| Incoming after first | 1B | A | 66.50 | 15.13 | 32.97 |
| Incoming after first | 1B | M | 65.61 | 13.23 | 36.30 |

| Earlier recall gain | Calendar | CSM | Drive | Email | HR | Hybrid | ITSM | Teams |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B | +0.27 | +1.71 | +4.67 | +0.69 | −1.36 | +3.52 | +2.86 | +0.91 |
| 1B | +0.67 | −1.70 | +0.39 | +2.92 | +2.30 | +1.84 | −2.07 | +1.56 |

Earlier complete-set coverage at 7B changes by +1.59 [−0.51, 3.80] at ten and +3.22 [0.66, 6.66] at sixteen. The fraction of top-ten slots offered to tools introduced after the earlier request changes by +0.10 [−0.42, 0.62]. These figures offer little support for an explanation based on a wholesale reduction of later tools in the shortlist. On the 120 later requests at arrival the 7B recall change is +0.67 [−0.34, 1.50]. Both systems retrieve every name at ten equally often in all eight domains. That rate is low, in part because some requests need more than ten names.

The primary result supports a small effect under this training setup. Do not transport the large household effect size to multi-tool selection. A full comparison needs the list-free, expanded-negative, frozen and current-only policies, and a stronger paper claim about forward transfer requires new task completions.
