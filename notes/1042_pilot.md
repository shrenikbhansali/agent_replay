# Balanced exposure can remove the average column preference while failing the routing task

[Design](1042_pre.md) · [OLMo 3 7B](../results/program/1042/o37pair.json) · [OLMo 3 and Granite](../results/program/1042/two.json). CPU 7883505, 7883732. Synthetic directories, controlled two-workspace execution, paired intervals by dialogue conditional on fits.

| Training | First column on X | Operation correct | Single X success | Both workspaces X | All eight X | Both workspaces C |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 86.98 | 65.75 | 33.16 | 0.46 | 0.00 | 0.85 |
| Keep | 98.43 | 93.17 | 46.55 | 0.06 | 0.00 | 0.12 |
| Full | 50.09 | 90.67 | 46.54 | 6.80 | 0.12 | 28.78 |

The primary effect on getting all eight X decisions right is +0.12 points [0, 0.38], from zero in both fits. The both-workspace X contrast is +6.74 [5.62, 7.91] and C is +28.66 [25.51, 31.73]. Getting a single X decision right changes −0.01 [−1.03, 1.00]. The aggregate first-column bias almost disappears. A change in predicted workspace on reversing the current columns persists 44.63% of the time. Wrong workspace on X remains 48.81%. Removing a population preference is insufficient to solve this kind of dependency. A system with an independently known workspace could keep the high operation quality and fill the code deterministically. Treat this as a boundary for aggregate calibration and success replay.
