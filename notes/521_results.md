# Interleaving isolated shopping sessions

20 December 2026. [Protocol](521_pre.md) · [worker](../src/site521.py) · [client](../src/bridge521.py) · [validation](../results/program/521/verified.json) · [population](../results/program/521/split.json) · [local staging](524_results.md).

All 256 interleaved sessions matched the 508 reference transcripts in their first views, 1,892 steps and final scores. We checked the observation, click targets, reward and terminal bit for each action and recomputed the score of the actual terminal product. The simulator ran entirely offline. The private worker gives the reader no product metadata beyond the page shown by the native text environment. Scores seen by the agent are those from the actions actually issued. Python 3.10 drives the published Pyserini backend behind a local socket, while Python 3.12 handles the collector. Time to write the validation receipt was 316.76 seconds.

| Development role | Requests | Products | Normalized query groups | Groups also in acquisition |
|---|---:|---:|---:|---:|
| Earlier fixtures and same-product exclusions | 331 | 255 | 143 | 83 |
| Initial acquisition | 384 | 384 | 148 | 148 |
| New-product diagnostic | 384 | 384 | 154 | 115 |
| Additional development | 3,641 | 3,641 | 220 | 148 |
| Reserved transfer | 1,429 | 1,296 | 61 | 0 |
| Excess same-product goals | 402 | 285 | 112 | 93 |

There were no extra product conflicts with the query holdout. All panels use the earlier [filtered 6,571](508_results.md) training goals. This split is specific to this wave. Overlap with past pilot development cannot be excluded. Multiple instructions can share a target product in the transfer panel. Query groups are units for analysis and partitioning only. The 500 standard evaluation and 1,000 development slots are absent from the worker.

Job 7845978 stopped because some numeric identifiers lost leading zeros when converted to strings. The initial intersection was 200/256. We retained the old code in [the archive](../logs/site521_unpadded.py). Job 7845989 used five-digit IDs and checked equality of all 6,571 public and private keys before playing. The correction changed session identity handling only. The terminal receipts and split above came from the corrected run.
