# Does moving the history away from its practice position help?

20 December 2026. [Matched training](486_pre.md) · [serving design](487_pre.md) · [training audit](../src/train486.py) · [scoring](../src/grade487.py).

### OLMo 7B draw 3731

First letter denotes practice, second denotes deployment. F puts history before the schema. S reverses them. D and M are the original direct and history-trained models. [Local implicit definitions](../results/program/487/olmo7/one/local.csv), [native later requests with closest local histories](../results/program/487/olmo7/one/native.csv), and [counterbalanced installations](../results/program/487/olmo7/one/field.csv).

| Practice | Implicit F (%) | Implicit S (%) | Native F (%) | Native S (%) |
|---|---:|---:|---:|---:|
| D | 49.17 | 41.67 | 56.23 | 54.31 |
| M | 6.67 | 12.50 | 55.11 | 54.63 |
| F | 1.67 | 4.17 | 52.08 | 56.55 |
| S | 7.92 | 2.08 | 54.63 | 57.99 |

The predeclared average of FS minus FF and SF minus SS on implicit definitions is **+4.17 pp [1.46, 7.50]**. Both signs support moving the history, yet performance remains very low for both new models. Solving both definitions is +2.08 pp [0, 5.00] and explicit conflict accuracy is +2.08 [−1.46, 5.42]. On installed fields alignment moves by +2.26 [1.12, 3.49] but accuracy moves +0.45 [−1.68, 2.71]. The same contrast on the ordinary queries with closest local history is +0.56 [−1.01, 2.08] with both new models preferring S. Even a real conditional effect on the diagnostic does not yet suggest a useful way to improve the agent.


### Zephyr 7B draw 3731

[Local definitions](../results/program/487/zd/one/local.csv) · [native later requests](../results/program/487/zd/one/native.csv) · [reconfigured fields](../results/program/487/zd/one/field.csv).

| Practice | Implicit F (%) | Implicit S (%) | Native F (%) | Native S (%) |
|---|---:|---:|---:|---:|
| D | 84.58 | 83.33 | 66.29 | 52.88 |
| M | 36.25 | 77.50 | 66.61 | 64.38 |
| F | 5.83 | 55.83 | 65.18 | 65.34 |
| S | 51.67 | 45.83 | 68.53 | 67.73 |

The primary interaction is **+27.92 pp [20.62, 35.42]**, with joint accuracy +24.58 [16.67, 32.50] and conflict accuracy +1.67 [−3.54, 7.50]. It is extremely asymmetric. FS is fifty points better than FF and SF is only 5.84 points above SS. The D comparison on native S needs inspection of truncated and invalid outputs. The native interaction among F/S is +0.48 [−1.52, 2.43]. On installed fields the alignment change is +1.31 [−0.30, 2.94] and overall accuracy −0.15 [−2.02, 2.10].

### Decision at 05:51 UTC

With the same direction in both model pilots but highly different magnitudes, run the remaining 3732 and 3733 pairs in both families. Include the same D/M actors for inspection and all predeclared contrasts, reporting both isolated direction effects and the corresponding validity and truncation differences. Allow up to eight additional GPU-hours. No claim of a practical treatment from an order mismatch will be supported by the constructed result alone. This replication answers a question about practice on a familiar test, with comparisons on two more realistic services. Any later intervention should demonstrate absolute performance against strong baselines on a separate forward stream.


## Three-draw replication

20 December, 06:57 UTC. All draws 3731–3733 are complete. [OLMo receipt](../results/program/487/olmo7/all/graded.json) · [Zephyr receipt](../results/program/487/zd/all/graded.json). The contrast equals (FS + SF − FF − SS)/2. It tests whether placing the earlier examples in the other position at deployment changes success when the training schedule is held fixed. Report percentage points, with 95% database-cluster intervals conditional on the trained runs and development set.

| Panel | OLMo 7B | Zephyr 7B |
|---|---:|---:|
| Implicit local definitions | +3.96 [1.60, 6.81] | +28.40 [22.29, 34.44] |
| Both local definitions correct | +1.94 [0.14, 4.58] | +25.83 [19.17, 32.50] |
| Valid SQL under local definitions | +6.11 [2.08, 10.21] | −1.88 [−3.47, −0.49] |
| Physical changes to fields, all cases | +0.30 [−1.76, 2.41] | +0.18 [−1.24, 1.56] |
| Field cases where the mapping matters | +4.95 [1.88, 8.40] | +3.19 [−0.83, 7.20] |
| Original 626 requests, nearest approvals | −0.05 [−1.44, 1.32] | −0.40 [−1.70, 0.87] |
| Original requests, gain over cyclic mismatch | +0.05 [−1.32, 1.36] | +0.13 [−0.90, 1.12] |

[OLMo definitions](../results/program/487/olmo7/all/local.csv) · [Zephyr definitions](../results/program/487/zd/all/local.csv) · [OLMo original](../results/program/487/olmo7/all/native.csv) · [Zephyr original](../results/program/487/zd/all/native.csv).

| Reader and task | DF | DS | MF | MS | FF | FS | SF | SS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMo implicit | 49.03 | 40.14 | 7.92 | 10.97 | 1.53 | 3.89 | 7.36 | 1.81 |
| Zephyr implicit | 75.14 | 84.58 | 39.03 | 73.75 | 10.14 | 53.89 | 50.69 | 37.64 |
| OLMo original | 56.50 | 55.01 | 55.86 | 54.63 | 53.62 | 56.18 | 54.47 | 57.14 |
| Zephyr original | 66.24 | 55.22 | 66.24 | 64.91 | 66.40 | 65.28 | 67.31 | 66.99 |

The local gain is large in Zephyr even with slightly worse validity. In absolute terms both moved policies remain weaker on the implicit task than the ordinary direct adapter with examples. On natural requests the aggregate mismatched-position advantage is negligible. The 175 changed-field cases are a subgroup and intervals across these readouts are descriptive. The study supports sensitivity to input position, with little evidence that routinely reversing it is useful for general skill transfer. Keep the strongest simple order as a control.
