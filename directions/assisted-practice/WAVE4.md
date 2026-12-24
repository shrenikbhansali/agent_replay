# What does success teach an agent about taking advice?

24 December 2026. [Working paper](../../paper/assistance/assistance.pdf) · [Numerical reproduction](../../paper/assistance/README.md) · [Original motivation](../PRIOR_WORK_FOR_NEXT_WAVE.md) · [Earlier wave](WAVE3.md) · [Existing manuscripts](../README.md) · [Closest prior work](../../notes/1190_literature.md). The [follow-up campaign](WAVE5.md) tests the role of source labels and replay order. The existing manuscripts have their own evidence and remain available separately.

## The question that survived the first experiments

Suppose two agents complete the same household task. One goes to the location the memory recommends. The other finds a different successful route. The training team now has two complete successes. Which recommendation should accompany which action when the experience is used again?

The answer matters because a successful record can supply two kinds of supervision. It demonstrates how to perform a task. It can also demonstrate whether the agent should defer to outside advice. Changing the association between a suggestion and the supervised choice may alter dependence on the helper, even when every training action is successful and both training distributions are identical. Whether that change is useful depends on the next helper and on opportunities to recover.

We can study this at three levels.

1. **One agent over time.** An agent improves today's results with help, saves its own wins and then updates its parameters from those records. Reuse the exact pre-update weights and hold the saved actions fixed. Measure the effect of recording, omitting or randomly retaining recommendations in practice. Measure retention as well as new performance. This is the [continuing agent experiment](../../notes/1203_pre.md).
2. **Transfer of experience.** Use a fixed collector with and without its memory. A fresh agent learns from successes matched by task. Separate the effects of *how the collector acted* and *what the student can see*. Also compare all acquired successes, alternative weighting rules, held-out model families and untrained agents.
3. **The association itself.** Create two training examples of the same decision. Supply the original and alternative answers together in the same optimizer update. Exchanging which answer goes with which prompt holds fixed the inputs, the answer multiset even within each decision pair, every update boundary and the number of supervised tokens. Measure reliance by changing only the recommendation on an identical future decision, and then evaluate the cost or benefit on complete tasks.

The third design is the main candidate for a paper. The first two establish whether it describes natural learning problems. The fact that a model can learn to copy a correct program is unsurprising. The substantive questions are how few changes to real successes change hundreds of later decisions, whether the effect is present across different tasks, and when changing reliance pays off. One way this paper could fail is if only the contrived program-copying condition exhibits a strong behavioral effect.

## What we have established on development tasks

* An OLMo 3 7B collector completed 37.50 percentage points more household goals and 10.94 more WebShop orders when its helper was available. In [three repetitions](../../notes/1198_qrepeat.md) with visible practice, Qwen3-8B students trained on those assisted successes were 11.01 and 15.97 points worse working alone than students trained on the collector's unassisted histories for the same tasks.
* The latter deficit is fragile. [Resampling without repeated positions](../../notes/1204_initial.md) changes both point estimates to small positive values in the first seed, mostly because the solo-log comparison gets worse. An explanation based on invalid outputs could cover the household deficit. [Worst-case corrections](../../notes/1211_pre.md) cannot explain the entire shopping deficit under the original sampling rule.
* [ScienceWorld](../../notes/1195_first.md) extends the identical-demonstrations test to 165 variations of all 30 task types without command menus. Independent practice beats assisted practice in solo score by 38.72 points for OLMo and 32.36 for Qwen. With the memory restored, the corresponding differences are −12.66 and +0.74. [AppWorld](../../notes/1181_results.md) is a low-competence boundary. The best single-program condition solves 7 of 57. A format failure can look like missing task knowledge.
* [Arbitrary feasible suggestions](../../notes/1206_first.md) at an otherwise identical decision let us diagnose reliance without needing to label the best action. An agent can obey two mutually exclusive recommendations when prompted separately. This changes the initial action. Only a whole episode can establish any effect on task completion.
* [Program generation](../../notes/1200_both.md) supplies an independent setting where two proposals can be checked automatically. With two complementary students, changing proposal–answer pairing can help one student under a weak helper while causing another student to lose correct solutions under a stronger helper. The [prospective transfer design](../../notes/1205_pre.md) asks whether a simple predictor can generalize to five additional advisers. These two-student interventions allow an individual learner's training answers to change.

All studies in this list condition on the available histories. Multiple student seeds do not constitute new collectors or independent task populations. Several studies reuse the same development requests, making them correlated diagnostics.

## Decision experiments

| Scope | Primary test | What would weaken the claim |
|---|---|---|
| [ALFWorld and WebShop](../../notes/1207_pre.md) | Swap 53 of 528 or 56 of 930 slot pairs from real successes, with everything else fixed within a single fit. Measure actual performance and reaction to two alternative recommendations. | A change in behavior in only one domain, a direction that switches across seeds, or changes as large under a numerical control. |
| [Spider and BIRD](../../notes/1208_pre.md) | Pair correct programs within each update of one learner. Sweep the number of exchanges and whether one program is practiced without help. Compare to ordinary independent practice. | A result confined to literal copying under the two visible, always-correct training proposals. |
| [Live recovery](../../notes/1210_pre.md) | Substitute one recommendation, then restore the normal helper. Retain identical continuations for identical actions. | Many different initial choices with little difference in reward, cost or completion would bound the practical risk. |
| [Action validity](../../notes/1211_pre.md) | Repair only illegal commands. Preserve every originally legal episode. | The household disadvantage could be largely an interaction with the controller. |
| [Self-training](../../notes/1203_pre.md) | Reuse exact original weights, include no update and evaluate earlier tasks. | The handoff result could disappear when the agent retains its own parameters. |
| [Coverage](../../notes/1204_pre.md) | Compare repeated slots, unrepeated positions, all eligible actions and all wins. | A collection advantage from more examples can outweigh any difficulty learning from them. |

### Held-out benchmark panels

The [interactive schedule](../../notes/1202_design.md) fixes 144 conditions across all 134 ALFWorld unseen games, 140 seen games and the first 500 WebShop test orders using the full catalog. It tests the original acquisition and practice interactions, three seeds, OLMo and Qwen, a simple half-visible intervention, deployment with and without help, control policies and an earlier between-fit target exchange. It does **not** test the new within-fit exchange on those populations.

The [program schedule](../../notes/1209_pre.md) fixes three draft generators and 64 student runs on all 1,034 Spider and 1,534 BIRD development requests. A [metadata-triggered amendment](../../notes/1209_amendment.md) replaces 17 training questions before any student or proposal scores. [Reference execution](../../notes/1209_population.md) leaves all tasks in the analysis. The local evaluator has bounded resources and a restricted SQL vocabulary. These are standard development splits scored locally. No hidden server tests are claimed.

The two plans cover different questions. Neither a favorable result on one nor a post hoc subset can rescue a failed conjunction on the other. Report both decisions before using the results to explain where generalization breaks down.

## Paper criteria

A behavioral paper needs replicated evidence that which action is paired to which recommendation matters, direct counterfactual behavior and a well-defined consequence for success or efficiency. State whether the behavior comes from learning to copy more or learning to resist a tendency already present in the base model. A method paper additionally needs a deployable way to choose what to show that beats simple independent practice, random omission, leaving weights alone and using the helper directly at matched cost. A claim about continual learning requires the same agent's update and retention evidence. A claim predicting advice value on new tasks requires a genuine holdout and a comparison to elementary predictors.

Keep the distinctions visible. Reliance here describes observed choices. We make no inference about a model's beliefs. Two solutions that return the same rows on one database may have different semantics. A random feasible recommendation need not be wrong. Outcome gaps reflect trajectory changes and recovery, as well as the first choice. The next manuscript should be organized around a single supported claim, with the other paths retained here even when they weaken that claim.
