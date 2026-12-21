# Which gains survive a change in how people ask?

20 December 2026 • [Prospective comparison](591_pre.md) · [Rewording](589_pre.md) · [Scoring](../src/language638.py) · [1B table](../results/program/638/olmo1/summary.csv) · [7B table](../results/program/638/olmo7/summary.csv)

Each pair uses the same ALFWorld training-source game, goal conditions, initial state and policy, with either its template request or its first human instruction in the preselected ordering. No learning occurs between the two presentations. Each cell is the number of wins in 120 games at 50 commands. P gives the agent only its weights. D also deploys learned procedures and episodic memory. The learners here trained on **template requests**. The independent human-trained agents in the [new acquisition study](624_results.md) have different histories and action interfaces.

| Template training history | 1B template P → D | 1B human P → D | 7B template P → D | 7B human P → D |
|---|---:|---:|---:|---:|
| Initial 120 | 6 → 64 | 6 → 16 | 90 → 95 | 49 → 48 |
| Demonstrations and uniform replay | 47 → 90 | 40 → 37 | 103 → 108 | 56 → 59 |
| Demonstrations and error prioritization | 32 → 83 | 9 → 29 | 101 → 106 | 51 → 61 |
| Agent attempts and uniform replay | 46 → 50 | 31 → 30 | 80 → 76 | 45 → 45 |
| Agent attempts and error prioritization | 40 → 50 | 16 → 33 | 93 → 90 | 46 → 54 |

The untouched model gets 0 and 0 wins at 1B, 8 and 4 at 7B. A fixed handwritten policy gets 115 on templates and 7 on human requests without training. Its low result on human requests helps distinguish what the simplified input grammar supplies.

The [uniform and prioritized rules](556_pre.md) allot one fourth of training positions to replay. Prioritization favors commands the current actor struggles to reproduce and the prior procedure is unlikely to cover. At the end of the demonstration stream, 691 of 696 household demonstrations were successful, including warm-up. The attempt streams differ across learners because only their own successes supply action labels after warm-up. Including the initial successes, uniform and prioritized runs have 386 and 363 at 1B and 518 and 533 at 7B. Comparisons across those streams include the effect of different data collection policies.

### Size and mechanism

On 1B after uniform demonstration replay, enabling the external components changes success by +35.83 points on templates [25.00, 46.26] and −2.50 on human requests [−10.16, 4.13]. The paired change in this advantage is −38.33 [−50.76, −25.83]. On 7B it is −1.67 [−9.80, 6.25]. In the 7B run, deploying the aids reduces model calls from 1,983 to 1,121 on templates and 3,934 to 2,988 on human requests. The aids can save calls when they add little accuracy. [1B effects](../results/program/638/olmo1/effects.csv) and [7B effects](../results/program/638/olmo7/effects.csv) use paired room resampling, conditional on the learner and the repeated development panel.

Of 120 requested intents, 48 occur in the initial demonstrations by procedure, object and destination, increasing to 99 by the end. Normalized template requests match 29 initial and 80 later training strings. None of the human strings matches training verbatim under the same normalization. A matched intent can involve a very different room and plan. These counts do not establish semantic novelty. The human annotation may also be ambiguous or wrong, so this measures robustness to the released annotations. It does not isolate a pure paraphrase effect.

Use both presentations, the same fixed judge and the original actions in the final report. Do not count two renderings as independent games. The motivation to change what we replay now includes the separation between inferring a goal and executing it.
