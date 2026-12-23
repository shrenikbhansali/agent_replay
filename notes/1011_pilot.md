# Does the benefit accumulate?

[Design](1011_pre.md) · [two trajectories on two fits](../results/program/1011/twopair.json) CPU 7882041 · [all trajectories for OLMo 3 7B](../results/program/1011/o37.json) CPU 7881979. Development. Each policy gathers its own accepted records from 305 additional practice opportunities with four versions per request. Two letters denote successive policies in chronological order. All test panels are unchanged, 730 requests in 320 test dialogues.

| Policy | Conflict X | Clean C | E | Original D | All six |
|---|---:|---:|---:|---:|---:|
| T | 43.63 | 68.42 | 34.38 | 63.15 | 28.22 |
| I | 54.52 | 67.67 | 53.36 | 61.51 | 42.40 |
| TT | 55.41 | 73.97 | 48.36 | 52.88 | 37.26 |
| II | 58.08 | 69.45 | 57.81 | 58.08 | 47.74 |

**The conflict gain shrinks.** II − TT is +2.67 [0.68, 4.67] compared to I − T +10.89. The paired change is −8.22 [−10.74, −5.71]. After round two, +5.62 on OLMo 3 7B and −0.27 on Granite. TT itself gains +11.78 versus T, while II gains +3.56 versus I. The gain compared with retrying TT is −6.64. Clean C suffers −4.52 in II versus TT, while D is +5.21 and all six +10.48. The two policies yield different experiences for round two. Do not call this a compounding adaptation gain.

On OLMo 3 7B, TT 47.67, TI 57.53, IT 54.66 and II 53.29 on X. Applying I to the latest history helps after T by +9.86 [6.83, 13.00], versus −1.37 [−3.05, 0.27] after I. The interaction −11.23 [−14.63, −7.86] is conditional on this learner. [1025](1025_pre.md) separates effects traveling through starting weights and the new data.

## Conditional effects across both fits

[Full four histories](../results/program/1011/two.json), CPU 7882179. I conditional on T at round two has +8.84 [6.78, 10.90] on conflict X. The same change conditional on I has −0.48 [−1.57, 0.62]. The interaction is −9.32 [−11.67, −7.03], with −11.23 and −7.40 in the two fits. TI achieves 64.25 on X, ahead of IT 58.56, II 58.08 and TT 55.41. However TI has only 50.41 on the unaided historical D, versus IT 58.29, II 58.08 and TT 52.88. Among learners who take the raw second stream, IT − TT is +3.15 [1.16, 5.14] conditional on these two learners. It decomposes into +6.99 on OLMo 3 and −0.68 on Granite. A lasting improvement on one agent is not a general advantage.
