# Transfer across dialogue services

[Plan](1133_pre.md) · [by service](../src/service1133.py) · [report](../results/program/1133/banks3.json) CPU 7896121 · [exposure plan](1134_pre.md) · [counting code](../src/exposure1134.py) · [pooled analysis](../results/program/1134/banks3.json) CPU 7896175. These are further descriptions of the same [three deterministic comparisons](1123_pilot.md). The service analysis was added after seeing the result for the pooled 633 other turns. The absent-target analysis was added after seeing the number of practice turns per service.

Changing the pairing of two approvals for a single banking request changes which vocabulary the three models use on **all nine other services**. The change reduces use of the competing method names by 15.25–46.08 points in each of those services, giving 31.51 points with services weighted equally. Within the changed request both retrieved calls are also banking calls. Practice records count semantic turns. All other columns show test counts or Large minus Agree in percentage points. Negative values are favorable for competing names and legal errors.

| Service | Practice | Test | Competing | Correct | Legal error | Translated |
|---|---:|---:|---:|---:|---:|---:|
| Banking | 27 | 97 | −43.99 | +61.86 | +1.72 | +0.34 |
| Buses | 29 | 68 | −46.08 | +29.41 | +17.65 | −18.14 |
| Calendar | 53 | 83 | −20.08 | +39.76 | +6.02 | −0.80 |
| Events | 0 | 74 | −15.32 | +17.57 | +6.31 | −4.05 |
| Flights | 4 | 59 | −15.25 | +20.90 | +25.42 | +3.95 |
| Hotels | 11 | 73 | −39.73 | +30.14 | +8.68 | +0.46 |
| Movies | 1 | 77 | −37.23 | +19.91 | +19.48 | −5.63 |
| Music | 0 | 74 | −39.64 | +21.17 | +16.67 | −4.50 |
| Rental cars | 9 | 75 | −36.89 | +16.44 | +16.44 | −7.56 |
| Services | 30 | 50 | −33.33 | +41.33 | +4.00 | −4.00 |

## What “absent” means

Music and events have zero supervised outputs among the 328 retained approvals. Both services occur on all 328 menus. There is one music and five events examples in the 164 retrieved pairs. Earlier acquisition included 41 music turns and 42 events turns. They are **missing practice targets**, with exposure to previous names and concepts. No later exact action name from either of the two evaluation registries for these two services occurs even as a substring in the 656 physical practice prompts. The substring test is conservative and other services have substring overlap. Registry identities are distinct across all four sets of 23 names.

On the 148 turns in these two services, competing names fall from 36.94 to 9.46%, a reduction of 27.48 [22.67, 32.26]. Correct calls rise 19.37 points, legal errors rise 11.49, and correctness after translation falls 4.28 points. On the remaining 485 non-banking turns the corresponding changes are −32.78, +27.97, +13.95 and −4.60. This is a post hoc comparison. It does not identify a causal effect of being absent from the practice log.

## Seven students, services and coverage

[Service report 7897701](../results/program/1133/moment7.json) · [exposure report 7897702](../results/program/1134/moment7.json) · [complete study 7897700](../results/program/1124/moment7.json). The smaller three students are included. All statements below use deterministic Agree as reference. No restriction on the student's behavior. Prior outcomes motivated these subgroups.

| Turns | N | Competing change | Correct first attempt | Legal error | After translation |
|---|---:|---:|---:|---:|---:|
| Banking | 97 | −37.56 | +42.27 | +4.86 | −0.29 |
| All other services | 633 | −22.68 | +19.63 | +10.13 | −3.79 |
| Seven others with practice targets | 485 | −22.80 | +21.41 | +9.90 | −3.24 |
| Events and music, no practice targets | 148 | −22.30 | +13.80 | +10.91 | −5.60 |

The banking change reduces competing method names by 45.71 [39.85, 51.70] points on the 65 turns for that operation and by 22.60 [21.05, 24.15] on the other 665. It reduces them in all nine nonbanking services (22.64 points with equal service weighting, 22.68 [21.11, 24.29] per turn). **The mean first-attempt gain is positive in each of the other nine services.** Service-level means do not imply unanimity for every model and service. With only the transplanted state (AL), the 633 nonbanking turns see 20.97 fewer points of competing names and a gain of 18.71 [16.98, 20.48] in first-attempt success. Without banking the corresponding first-attempt gain from weights alone (LA) is 4.67 [3.86, 5.50].

Events and music supply no target for practice. Both were acquired earlier and occur in all menus. They appear in the retrieved pairs five times and once, respectively. Both examples in the changed question are banking. On the 148 turns of these two services the Large gain in first-attempt accuracy is 13.80 [10.64, 17.09]. Legal errors rise 10.91 [7.96, 14.10] and translated success drops 5.60 [2.76, 8.51]. The optimizer-only AL intervention cuts competing calls by 20.27 [17.16, 23.47] and gains 12.74 [9.94, 15.58] on first attempts. This demonstrates transfer to previously seen services with no new supervision as answers in this log. Both showed up as text in other inputs.

