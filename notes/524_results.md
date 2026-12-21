# Native shopping on node-local files

20 December. [Plan](524_pre.md) · [worker launcher](../src/stage524.py) · [verification receipt](../results/program/524/verified.json) · [log](../logs/ed-local524-7846031.log). GPU and CPU clients need an identical, fast reset protocol for replay.

A one-time copy of 7,016,517,821 bytes took 27.51 s. Streaming digests for each file matched the source. Terminal score, action menu, text, query results and termination all matched on 256 checkouts and 1,892 commands. The split manifest was byte-identical to [521](521_results.md). The complete receipt took 113.68 s including staging, compared with 316.76 s on shared storage. This is a one-run engineering comparison. It includes changing filesystem and cache conditions. No changes were made to the action budget or text.

The call to the local context manager during initial 525 job 7846086 failed a source check before creating a session. The temporary worker path was incorrectly used for validating the earlier client. We kept the successful test and the client hashes intact. [The corrected entry point](../src/shop525.py) validates both original receipts and then selects the staging launcher when creating the child. Use that entry point for subsequent policies. All [original code and failed output](../runs/failed525_7846086/) are retained.
