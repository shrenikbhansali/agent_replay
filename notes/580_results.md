# The routes to almost identical scores are different

20 December 2026 · [Known scores](564_results.md) · [Follow-up](580_pre.md) · [Code](../src/contact580.py) · [Disagreements](../results/program/580/olmo7/bank1/I/UGEN/summary.csv) · [First source](../results/program/580/olmo7/bank1/I/UGEN/origin.csv) · [Across releases](../results/program/580/olmo7/bank1/I/UGEN/lifetime.csv) · [Model calls](../results/program/580/olmo7/bank1/I/UGEN/usage.csv).

OLMo 2 7B Instruct, paired supervised G versus U, interleaved order. Each evaluation request appears at six releases. Counts below are paired observations, not independent samples. A gain is a success under G and failure under U. A loss is the converse. The state and all prior commands agree at the first divergence. For a difference in generated text the model prompt digests agree too.

| Domain | Pairs | Different command at some point | Gains | Losses | Both issue no model calls | G acts entirely through retrieved memory |
|---|---:|---:|---:|---:|---:|---:|
| ALFWorld | 720 | 466 | 41 | 40 | 3 | 2 |
| BabyAI | 1,008 | 428 | 51 | 30 | 58 | 66 |
| WebShop | 1,440 | 90 | 12 | 10 | 1,193 | 1,297 |

**ALFWorld.** In 420 of the 466 disagreements, the first two different commands both came from the readers. There were exactly 32 gains and 32 losses in that group. The positive gap at releases two and three comes with reversals. Of the 49 ALFWorld requests with a difference in success at least once, 10 changed the direction of that difference at some later point. On 39 of 49 the two outcomes agree at the last release. A nearly zero average here can conceal considerable behavioral change.

**BabyAI.** On 312 trajectories both first-different commands came from the readers, with 33 gains and 22 losses. The other disagreement sources account for 18 gains and eight losses. G has positive net counts in every block (+6, +2, +5, +5, +1, +2). Among 44 requests with any success disagreement, 12 show a reversal. The two outcomes agree at the last release for 34 of these requests. The [paid-interface test](579_pre.md) checks generalization in this setting.

**WebShop.** G and U issue exactly the same action sequences for all 240 requests at four of six releases. At release two they differ on 65 requests, at release five on 25. G operates without invoking the language model on 1,301 of 1,440 episodes. In 1,297 of these the memory operation alone supplies every action. Each of the 20 distinct requests with any difference in success ends with equal outcomes. Updating the actor may influence the action policy through its role in fitting the procedure, even if the actor is never called during a game.

The three environments separate three possibilities. Nearly balanced wins and losses can mask behavioral changes, partial disagreement can produce a consistent net advantage, and an external procedure can make different weights almost irrelevant during execution. These descriptive patterns motivate the component interventions. They do not assign causal credit for an episode to the first command that changed.

Audit 7848104 initially tried to find E versus start and N versus start in the set of prespecified contrast rows. Those two exploratory comparisons exist only through the measured means. Run 7848106 recomputed all differences against the appropriate means and every available contrast, with full receipt checks. No commands or earlier results changed.
