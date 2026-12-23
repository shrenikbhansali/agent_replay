# When the logs contain exactly the same successes

[Plan](1144_pre.md) · [order intervention](../src/order1144.py) · [analysis](../src/report1144.py) · [block report from CPU 7898870](../results/program/1144/block.json). Development. All arms credit exactly the same 1,024 prompt and answer pairs in the same 128 batches, with the same 128-step order of edits, answer strings and triple counts at each update. They differ in when each batch of wordings receives its credit. The learning rate is constant through both passes. BlockE means O then E and BlockO means E then O.

| Training order | E tests | O tests | All calls | Opposite | Valid | All 32 |
|---|---:|---:|---:|---:|---:|---:|
| O then E | 98.06 | 96.42 | 97.24 | 1.16 | 99.08 | 68.20 |
| E then O | 97.42 | 97.99 | 97.70 | 0.87 | 99.12 | 77.50 |

The benefit of having seen a combination in the second pass was only **1.11 points [0.89, 1.32]**, well below the five-point target. E tests gained 0.64, O tests 1.57. By learner the mean effect was +0.61 (OLMo 3 7B), +4.02 (OLMo 2 7B), −0.12 (Granite), +0.16 (Phi-4) and +0.88 (OLMo 2 13B). The corresponding effect on opposite images was −0.99 points. There is still a 9.30 point difference on the stringent all-32 endpoint. Conditional intervals resample geographic pairs and hold the learners fixed.

The contrast in [1138](1138_pilot.md) was 22.12 points. This comparison changes training duration, learning rate and the support of the log at the same time. A [matched repeat test](1147_pre.md) was specified after observing Block, to test which change matters. The additional schedules in the original plan further test timing at constant coverage.
