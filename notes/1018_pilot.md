# A costly correction on real changes to a booking

[Protocol](1018_pre.md) · [matched approvals and unaltered replay](../results/program/1018/original.json) · CPU 7881661, 7881724, 7881770, 7881820. Development. OLMo 3 7B has 164 approvals and 146 pairable records. Granite 8B has 246 and 216. Only 26 and 48 approvals have a demonstrably silent constraint. Earlier values are manipulated during training only.

On 444 natural TicketTalk overwrites the primary decoder is given the correct method. **All other fields must be right**, including values neither mentioned nor changed by the latest user. The free column requires choosing the method too. Units are percentages, except for differences in points.

| Replay | Full given method | Emits stale | Edited right | Silent right | Free full |
|---|---:|---:|---:|---:|---:|
| Original | 38.63 | 10.59 | 60.81 | 92.45 | 14.30 |
| Match | 36.60 | 10.47 | 60.02 | 92.23 | 12.16 |
| Cross | 33.22 | 2.93 | 65.32 | 83.00 | 13.74 |
| Cross − Match | −3.38 | −7.55 | +5.29 | −9.23 | +1.58 |
| Cross − Original | −5.41 | −7.66 | +4.50 | −9.46 | −0.56 |

Cross − Match is −3.38 [−5.52, −1.24], with −6.31 and −0.45 by model. Cross − Original is −5.41 [−7.77, −3.04], with −8.11 and −2.70. The conflict training makes the edited value more reliable and suppresses the wrong value, yet harms complete arguments. Training largely changes operation while evaluation largely repeats it. Free method selection is plainly a major bottleneck. This is a failure of the simple transfer recipe on the registered primary measure. [Study 1022](1022_pre.md) separately tests whether conflict paired with a need to retain the rest of the previous state is more effective.

[Additional comparison](../results/program/1018/twobase.json), CPU 7882245. Given the method, historical B is at 38.51, replay of all original successes 39.19 and Cross 33.22. Free exact calls are 14.30, 15.54 and 13.74. The negative result on full arguments is robust to adding these baselines. Keep [1022](1022_pilot.md) separate because it changes which operation is practiced.
