# When should a learning agent see the help that made it succeed?

**Active experiments** · [Can two equally good sources acquire different influence?](WAVE5.md) · [Read the draft](../../paper/assistance/assistance.pdf) · [What does success teach an agent about taking advice?](WAVE4.md) · [Earlier evidence](WAVE3.md) · [Interactive pairing](../../notes/1207_pre.md) · [Program pairing](../../notes/1208_pre.md) · [Tests of recovery](../../notes/1210_pre.md). Follow the active brief for the scope of each claim and the results that could change the paper.

**[Second wave and Qwen results](WAVE2.md)** · [Full-agent WebShop protocol](../../notes/1171_pre.md) · [Matched exposure experiment](../../notes/1175_pre.md) · [Released environment check](../../notes/1172_results.md). The first-wave rationale follows.

23 December 2026 · Active exploration. [Results](results/README.md) · [Interactive comparison](results/explore.html) · [Next experiments](NEXT.md) · [Reproduction and jobs](experiments/README.md) · [Paper outline](drafts/outline.md) · [Original proposal](../PRIOR_WORK_FOR_NEXT_WAVE.md) · [Benchmark plan](../BENCHMARK_PLAN.md).

**What changed.** Giving a training example a useful suggestion can reduce what an agent learns to do independently. The strongest test holds the successful demonstrations and the number of suggestions fixed. Changing which decisions receive a suggestion moved OLMo's ALFWorld success without help by 48.89 points across three seeds. Compared with a simple randomized schedule the gain from targeted withholding was 9.17 points. Compared with omitting every hint there is no clear overall advantage. See the [results and checks](results/README.md) before treating this as a method.

The five-family ALFWorld comparison gives us a stronger direction than the previous experiments on constructed conflicts alone. The [WebShop recommendation study](../../notes/1162_results.md) gives us a reason to be precise. Three learners almost always followed the advice. Only one showed a clear relative loss in full purchases when that advice was taken away. The result we can defend is an interaction between practice, available information and a controller. The proposed link to later generations of learners remains a testable hypothesis.

On [120 additional scenarios](../../notes/1166_results.md), the selective strategy met the two point predictions against random placement, with uncertainty spanning zero. Omitting all hints won ten more unaided games on OLMo. The strongest follow-up is now a direct test of what the verified histories teach. The [next experiment](NEXT.md) identifies the exact collector jobs, controls and 212 scenarios set aside for this purpose.

**Recommendation.** Separate three decisions that an agent builder usually makes together. Should a memory guide data collection? Which decisions should the model practice with the memory visible? Will the deployed agent still benefit from asking it? The same, fixed memory can improve an agent or impair it depending on how the model practiced. The larger goal is to find a way to update an agent that can work on its own and still use genuine evidence when it is available.

## What the earlier papers contribute

| Earlier paper | What to bring forward | What to challenge |
|---|---|---|
| [2 · Verified answers](../verified-successes/README.md) | Hold successful labels, order and optimizer steps fixed. Reassign the information present when each answer receives credit. | Can a difference survive full execution with normal feedback? |
| [3 · Lookup](../../paper/skill/replication.tex) | Cross practice with memory and the search procedure. Evaluate both benefits and newly introduced failures. | A simpler procedure did well in the original comparison. Include it here. |
| [4 · Successors](../../notes/344_results.md) | Hold the recipient fixed. Compare the teaching value of logs from different collectors. | A collector can change coverage, trajectory length, information and label quality at once. Report overlap, all incoming tasks and identical-action controls separately. |
| [5 · Practice](../../paper/agent/start.tex) | Test skills with and without help. Prioritize practice on decisions an aid can hide. | A cheap mixture of prompts may work just as well. Compare at matched intervention counts. |

The initial hypothesis was that a productive helper might make the agent a worse teacher by skipping useful search. [The first experiment](../../notes/1153_results.md) found shorter histories. Its OLMo student learned **more** from those histories when the hints were omitted. The other intervention, exposing the hints while teaching those exact same successful actions, changed which deployed system won. The two questions have different answers. Treat the comparison with the hash script as a weak-baseline test. A hand-designed prior competes well.

## Originality and the higher bar

[Fine-tuning with RAG for Improving LLM Learning of New Skills](https://arxiv.org/pdf/2510.01375) already removes hints from successful demonstrations on ALFWorld and WebShop. Its SFT comparison changes the source of the trajectories. [ASCENT](https://arxiv.org/abs/2610.05303) uses success as privileged information for training persistent agent weights. [Causal Confusion in Imitation Learning](https://arxiv.org/abs/1905.11979) explains why additional information may hurt an imitator. [PivotOPD](https://research.nvidia.com/labs/lpr/pivotopd/) explicitly trains recovery. Avoid claiming priority for stripping hints, learning from success or recovery training.

A credible contribution would explain **which experience makes a particular helper worth consulting**. Measure the sign of help at fixed weights, the effect of practice at fixed support, and the best response to a changing deployment regime. Make a prediction before testing a new task family. If a simple mixture closes the gap, show the cost of specialization and the strength of that simple control. If targeted practice reliably beats mixing under the same budget, isolate the beneficial decisions and test transfer. An interaction on one development split does not establish a new learning principle.

## What would change the direction

1. If constrained action selection or a cheap loop guard eliminates the difference, lead with the controller boundary and quantify the saved inference or retraining cost. Distinguish off-menu actions from actual simulator failures.
2. If a prompt with an uninformative cue in the same format restores performance, the cost was largely a change in format. Test shuffled suggestions and stale but plausible priors before attributing it to reliance on facts.
3. If WebShop does not move, say so. Its preview intervention gives the student new evidence about product attributes. An ALFWorld cue instead predicts where to look, without exposing new observations. This distinction motivates a future prediction, not a retrospective explanation of a null.
4. For the stronger continual-learning claim, freeze wave-one weights. On separate training tasks let each agent collect verified trajectories once. Exchange the resulting archives between fresh recipients and continuing agents. Match common successes separately, include collection failures and costs, and measure retention and forward transfer. Run the same procedure in more than one environment.
5. Advance only after replication across seeds, standard environments and the required OLMo and Qwen learner families. Gemma, Phi, Mistral and Granite add informative tests. An unrun cell stays unrun. Use official evaluations only under a separate frozen protocol. Protect the earlier study boundaries in the [index](../README.md#data-boundaries).
