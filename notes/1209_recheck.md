# Recheck of the BIRD student generations

24 December 2026 UTC · [Original protocol](1209_pre.md) · [Clock amendment](1209_time.md) · [Reference and proposal verification](../results/program/1209/clock_audit.json)

CPU job 7939682 verified both evaluation inventories using the enrollment clock. The original 2,568 reference statuses and result sizes and 7,704 proposal scores all agree. The syntactic screen flags 40 BIRD references and no Spider references for the planned date sensitivity.

The clock assertion stopped each of four CPU verifiers after generation. The frozen-time [verification wrapper](../src/fixed1209.py) required the pre-existing Slurm receipt, original generation hashes and relevant failure log, then graded the same outputs. The table links the additional provenance hashes. No new generation entered a comparison.

| Batch | Student | Exchanged | GPU | First verifier | Replacement verifier |
|---|---|---:|---:|---:|---:|
| bx234 | OLMo | 0 | 7937130 | 7937131 | [7939977](../results/program/1209/7937130/clock.json) |
| bx235 | Qwen | 0 | 7937166 | 7937167 | [7940054](../results/program/1209/7937166/clock.json) |
| bx241 | OLMo | 298 | 7937633 | 7937634 | [7940071](../results/program/1209/7937633/clock.json) |
| bx242 | Qwen | 298 | 7938056 | 7938057 | [7940617](../results/program/1209/7938056/clock.json) |

CPU job 7940695 passed the [joint provenance test](../src/paired1209.py) for all four pairs of Spider and BIRD jobs. This checks 4 × 2,568 × 4 student outputs. It confirms the technical recovery. The scientific decision still requires the full registered experiment, including all original comparisons and the separate date sensitivity. The local executor retains its other limitations, including the 18 unscorable BIRD references documented at [enrollment](1209_population.md).
