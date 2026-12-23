# Do the agents change the evidence for their own next update?

[Protocol](1010_pre.md) · [first two histories](../results/program/1010/two.json), CPU 7881473, 22 December 2026. Development. Compare the acquired parent B, actual verified replay T and independent replay I on 305 new practice requests in 130 nonoverlapping conversations. All options for the two languages are offered in equal proportions. Average the OLMo 3 7B and Granite 3.3 8B fits within each case for accuracy and use success-weighting over both streams for the induced bias. Paired intervals resample whole dialogues.

| Starting policy | Accuracy, matching | Accuracy, conflicting | All four displays right | At least one right | Excess matched share in next successes |
|---|---:|---:|---:|---:|---:|
| B | 67.54 | 34.43 | 5.57 | 85.74 | 16.75 |
| T | 81.48 | 60.66 | 37.05 | 89.18 | 9.15 |
| I | 82.05 | 77.54 | 66.56 | 89.51 | 1.81 |

**I changes which displays yield successful experiences for the next learner.** The paired conflict gain +16.89 [14.55, 19.33] is +23.77 on OLMo 3 7B and +10.00 on Granite. A current v1 menu with old examples gives +30.00. Matching displays move +0.57. The chance of at least one successful view is nearly the same (+0.33), but the probability all four work improves by 29.51. The excess matched share above independently pairing the same accepted counts goes down by 7.34 points [6.34, 8.37] relative to T.

**Ordinary replay also helps.** Compared with B it raises conflict accuracy by 26.23 [23.39, 29.08] and reduces bias. The data support accelerating adaptation and changing the next stream, without establishing that the advantage lasts after another update. The languages here are familiar H and v1 on new requests. [1011](1011_pre.md) returns the trained models to the separate v2/v3 test. The second update uses each model's own proposed calls.

## Five learners and a fixed-support control

[Five pairs](../results/program/1010/fivepair.json), CPU 7882370. Across OLMo 3 7B, Granite 8B, OLMo 2 7B and 13B and Phi-4, I − T changes accuracy on subsequent conflicts from 56.13 to 76.49, **+20.36 [18.48, 22.27]**. The by-model effects are +23.77, +10.00, +32.46, +22.95 and +12.62. Matching displays move +0.36, all four correct +30.56, any correct +0.13. The comparison is on the next 305 practice opportunities, with historically familiar versions, distinct from test success on unseen versions.

[Switch](../results/program/1010/twoswitch.json), CPU 7882210. For the first two fits, Switch on the next stream obtains 80.90 on conflicts, 84.59 on matching, 71.64 on all presentations and 90.33 on any. Its increase over T on conflicts is +20.25 [17.69, 22.86], +24.43 and +16.07 individually. The excess agreement among subsequent approvals falls from 9.15 to 1.44. The behavior can change without increasing the number of rows credited to each request.
