# A single banking record changes later calls through AdamW

[Protocol](1124_pre.md) · [deterministic controls](1123_check.md) · [training](../src/fixed1123.py) · [aggregation](../src/reportfixed1123.py) · [three learners](../results/program/1124/moment3.json) CPU 7896385. [Service analysis](../results/program/1133/moment3.json) CPU 7896386 · [exposure analysis](../results/program/1134/moment3.json) CPU 7896387. Development. This is a new task for the hybrid-state experiment in [1119](1119_pilot.md), which builds on [Liu and Li](https://arxiv.org/abs/2608.19762).

Use the step-four banking turn selected before training in [1123](1123_pre.md). The treatments give credit for the two identical correct calls in different example contexts. The approved calls, prompt marginals, training costs and 37 remaining batches are fixed. In each cell the first letter indicates which parameters were used after the changed step and the second indicates the source of the AdamW buffers. A is Agree, L is Large. All numbers are percentages on 730 human dialogue turns and three students. Other means use of a competing method when the active menu and example vocabularies conflict.

| Source | Other | First correct | Valid | Legal error | Translated correct | Matched | Direct | All three correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AA | 42.79 | 23.93 | 33.11 | 9.18 | 68.08 | 70.73 | 47.63 | 13.24 |
| AL | 11.83 | 53.79 | 73.79 | 20.00 | 65.39 | 71.87 | 51.14 | 32.51 |
| LA | 35.25 | 31.37 | 42.24 | 10.87 | 67.67 | 71.28 | 48.63 | 18.36 |
| LL | 9.59 | 54.66 | 75.66 | 21.00 | 64.20 | 72.05 | 52.60 | 34.34 |

The planned three-learner test passes. At fixed A parameters the change of moments alone reduces use of competing methods by **30.96 points [28.74, 33.15]**, with +40.41 for Granite, +30.00 for Phi-4 and +22.47 for OLMo 2 13B. The increase in first-call success is 29.86 [27.23, 32.45]. Legal errors rise 10.82 [9.09, 12.62], and a caller that translates names instead loses 2.69 [1.06, 4.38]. At fixed L parameters, the corresponding reduction in competing names is 25.66. The difference between these two reductions is 5.30. Averaging the two paths assigns **28.31** points [26.28, 30.26] to the buffers and **4.89** [4.20, 5.60] to the parameters. The analogous split for first-call improvement is 26.58 and 4.16.

## Does it travel across operations?

The changed banking request has two banking demonstrations. On the other 665 turns that call a different operation, swapping the buffers alone at A weights reduces competing names by 28.47 points [26.23, 30.65]. On the 633 turns outside the entire banking service the reduction is **29.33 [27.08, 31.68]**, higher than five in each of nine other services, versus 5.85 for parameter change alone at A state. The mean of the two paths assigns 27.51 to buffers and 4.03 to parameters. First-call gains from the AL comparison in non-banking services are 25.49, accompanied by 12.32 points more legal errors and 3.21 points less accuracy with vocabulary translation.

On two services without practice targets, music and events, the AL comparison reduces competing names 25.00 [20.66, 29.48], adds 18.92 to first responses and costs 2.93 with translation. They do occur in prior acquisition, the menu and some examples. See the [exposure counts and exploratory subset caveat](1133_pilot.md). Swapping the buffers deliberately changes a training trajectory. This finding concerns how a history affects future learning under the given optimizer. It does not imply a change to responses at the instant of intervention.

## All seven models, identical checkpoint weights on a dialogue update

[Full report 7897700](../results/program/1124/moment7.json) · [within service](../results/program/1133/moment7.json) · [exposure groups](../results/program/1134/moment7.json). The first letter below identifies the weights immediately after step four. The second supplies AdamW state. A means agreeing throughout and L means the Large intervention on the banking turn. All systems get exactly the same 37 subsequent updates. Endpoints are the deterministic controls reported in [1123](1123_pilot.md).

| Weights and state | Competing | Correct | Legal error | Translated | Matched | Direct | All three |
|---|---:|---:|---:|---:|---:|---:|---:|
| AA | 42.17 | 23.54 | 8.28 | 65.60 | 68.85 | 49.55 | 15.09 |
| AL | 19.67 | 44.76 | 16.73 | 62.82 | 68.51 | 51.70 | 29.55 |
| LA | 36.46 | 29.24 | 9.88 | 64.76 | 68.65 | 49.57 | 19.22 |
| LL | 17.51 | 46.18 | 17.71 | 62.27 | 68.43 | 51.82 | 31.02 |

**Identical weights with different optimizer states yield a 21.21-point first-attempt gain [19.45, 22.99]** for AL over AA. The individual gains are 19.86, 39.59, 4.38, 15.34, 34.66, 7.95 and 26.71 in manuscript order. This comes with 22.50 points [20.95, 24.07] less use of competing names, 8.45 points more legal errors and a 2.78-point loss with translation. LA at AA state gains 5.69 [4.85, 6.53] on first attempts. Do not add the two fixed-Agree effects. The total is 22.64 and the interaction is −4.27. Averaging the two orders of replacement allocates 19.08 [17.50, 20.65] to optimizer state and 3.56 [2.99, 4.14] to weights. The corresponding contributions to reducing competing names are 20.72 and 3.93 points.

The AL comparison holds parameters fixed before resuming. It does not assert any difference in outputs immediately after step four. This design follows the intervention in [Liu and Li](https://arxiv.org/abs/2608.19762). Our evidence concerns fully correct calls, otherwise valid mistakes, the conflict with translation, and generalization of a particular example to services absent as practice targets.

