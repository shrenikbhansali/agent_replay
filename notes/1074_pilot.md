# When the same verifier goes from perfect to misleading

[Design](1074_pre.md) · [implementation](../src/gate1074.py) · [seven matched acquisition histories](../results/program/1074/seven.json), CPU 7886433. Development. Exact membership checks and analysis on the already generated WMS transactions. No retraining.

Check that the returned image is nonempty and has the requested display settings. Then require the original coordinate values to be preserved up to order, first for the full box and then within each corner. The check has the current proposal and previous literal box, with **no version or orientation information**. It does require the display predicate. This was motivated by the [locations of false approvals](1070_pre.md) on practice.

| Panel | Agents × calls | Exact admissions | Wrong under display + content check | Wrong with all four numbers checked | Wrong with each corner checked |
|---|---:|---:|---:|---:|---:|
| Practice | 7 × 1,024 | 5,827 | 61 | 9 | **0** |
| Single | 7 × 400 | 2,300 | 22 | 2 | **0** |
| Dual | 7 × 1,600 | 9,031 | 1,799 | 1,598 | **1,588** |
| Third profile on Dual | 7 × 1,600 | 8,937 | 1,695 | 1,314 | **1,304** |

All of the exact admissions survive these checks. Requiring a consistent permutation across corners as well gives the same counts. Every practice record matches the strong admission decision in each of seven histories, so the [strong 1067 fits](1067_pilot.md) could also have been selected using this corner check for these practice logs. This adds no new fits. Half and I would still need alternate previous presentations.

For Single the other place produces an empty map. The Dual examples deliberately have two plausible, populated regions. In Dual and the third profile probe **every** false positive remaining after checking corners is the exact alternative image. This exposes a wrong action in 14.18 [13.57, 14.78] percent of all Dual decisions after matched acquisition, 11.64 [11.09, 12.21] with the third profile. The rate is over **all** attempts. The fraction of accepted Dual decisions that are wrong is 1,588 / 10,619 = 14.95%. Locations and models here are selected. These rates cannot estimate the incidence on natural traffic.

After strong T, Half and I, residual errors of the consistent-permutation check affect 1.51%, 0.12% and 0.02% of Dual attempts, respectively. The third profile again changes the picture, with **6.50%, 5.43% and 7.72%** residual errors. Intervals are paired by geography and condition on the seven agents. The same 200 pairs contribute to Dual and the third profile.

