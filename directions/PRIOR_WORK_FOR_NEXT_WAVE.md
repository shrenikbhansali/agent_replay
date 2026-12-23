# Before the next wave, revisit what the agent learns from its own success

**Internal research handoff · 23 December 2026**  
[Direction archive](README.md) · [Benchmark plan](BENCHMARK_PLAN.md) · [Unfinished comparisons](PAUSE.md) · [Earlier study records](earlier/README.md)

## The opportunity

**Can making an agent better today make it a worse learner tomorrow?** A stronger controller or memory can rescue a task. That rescue changes the experience available to the model, the mistakes a verifier can detect, and the examples a successor can learn from. A gain in current task completion could therefore come at a cost to future independent performance. The archive contains evidence for individual links in this chain. The full claim remains open.

**Read the older [lookup paper](earlier/drafts/skills.pdf) before choosing the next experiment.** It has a held-out result connecting training, retrieval and the search procedure. The [practice paper](earlier/drafts/agents.pdf) explains how a memory hit can hide a learning opportunity. The [successor paper](earlier/drafts/handoff.pdf) shows how feedback changes what a later learner sees. The [verified-answers draft](verified-successes/drafts/verified.pdf) supplies the most controlled test of what correct answers can transmit. These four manuscripts could inform one decisive experiment. Their individual results cannot be pooled into a single effect.

## What is actually in the archive

The 13 archived PDFs represent **10 distinct manuscripts**. Three are line-numbered review copies of the lookup, practice and successor papers. Several manuscripts share experiments or evolved from one another. The ordering below is a judgment about research value for the current agent-learning project. It is based on the drafts and internal reports, without a fresh external novelty review, proof audit or experimental replication.

| Priority | Manuscript | What to recover and what limits it |
|---|---|---|
| 1 · Strongest current evidence | [What Does Replay Teach an Agent to Rely On?](replay-calibration/drafts/replay.pdf) | Matched replay, a mechanism for tool selection, two repairs and [five confirmed hypotheses](../notes/919_confirmatory_results.md). Preserve this draft independently. The [interactive effect](../notes/889_results.md) was much smaller. |
| 2 · Highest potential | [Identical Answers, Different Mistakes](verified-successes/drafts/verified.pdf) | Change only which context receives credit for a verified answer. Trace the effect into the optimizer and another learner. Compelling causal controls, substantial reliance on constructed conflicts. |
| 3 · Most overlooked | [What Should a Learning Agent Look Up?](earlier/drafts/skills.pdf) | Practice changes the relative value of search and memory. [Held-out interaction](../paper/skill/replication.tex) across two sizes and eight fits. A simple memory rule was competitive with adaptive allocation. |
| 4 | [What Can an Agent Teach Its Next Version?](earlier/drafts/handoff.pdf) | A teacher that learns from rejections can improve a successor trained on successes alone. [Eight stream orders](../notes/344_results.md) support a 3.34–4.91 point gain in one constrained TaskBench domain. Effects vary by domain and learner. |
| 5 | [What Should an Agent Practice After It Succeeds?](earlier/drafts/agents.pdf) | Test each success with and without stored corrections. Learned planning rules transferred to 791 rewritten requests, gaining 8.85 and 13.27 points at 1B and 7B. The effect of weight updates varied across sources. |
| 6 | [Can Practice Restore a Rule It Cannot Teach?](earlier/drafts/continual.pdf) | Practice compatible with every old rule can restore history-specific behavior. At 7B, exact success across all assignments rose from 3.4% to 39.8%. The finite rule set gives a powerful external recovery baseline. |
| 7 | [Can a Continually Learning Language Model Still Take a Correction?](earlier/drafts/earlier_151.pdf) | Moving corrections earlier cost 24 and 27 points on CLINC150- and BANKING77-derived tasks while ordinary accuracy changed little. The timing result used a 1B model and simulated policies. |
| 8 | [How Many Corrections Does a Forgetful Agent Need?](earlier/drafts/visitors.pdf) | Measure the user feedback required for recovery. The agent exploits residual scores despite poor direct recall. The strongest result assumes a known inventory of profiles. |
| Separate theory project | [Can Four Batches Replace a Sequential Model Audit?](earlier/drafts/rare.pdf) | A claimed three-versus-four-batch separation for estimating regressions under a particular risk criterion. Preserve the finite certificates and seek independent proof review. |
| Separate theory project | [What Is a Second Round Worth in Model Evaluation?](earlier/drafts/main.pdf) | Analyzes when a pilot and a second batch approach the accuracy of sequential evaluation. Assess its assumptions and overlap with the four-batch work separately. |

Two additional **incomplete source drafts** are [A Trial That Trains Its Own Challenger](../paper/revisions.tex), about evaluating a student on a queue that also teaches it, and [How Many Labels Does Unbiased Least Squares Need?](../paper/linear.tex), a separate statistical problem. Both refer to missing sections. The [earlier archive](earlier/drafts/README.md) lists manuscript sources and review copies.

## Four results worth designing around

1. **A retrieval choice can reverse which search policy wins.** On 1,321 held-out requests covering 314 tool pairs, collecting two manuals together went from a 4.71-point advantage with a random memory key to a 3.24-point disadvantage with targeted retrieval at 7B. Changing practice reduced those effects to +0.29 and −0.59. The resulting three-way interaction was 7.07 points at 7B and 5.02 at 1B, positive in all eight fits. See the [locked design](../notes/272_test_pre.md) and [results and simple controls](../paper/skill/experiments.tex). This is evidence that components interact. It leaves the best deployable policy open.
2. **High immediate accuracy can hide different amounts of learning.** In [Study 927](../notes/927_results.md), ordinary replay and distillation both reached 87.11% with full support at 7B. Without support they reached 79.69% and 86.13%. Both used 768 verifier calls. They collected different histories, so fixing the training archive is an important next control.
3. **Better first attempts can leave fewer recoverable errors.** In [Study 1061](../notes/1061_pilot.md), keeping successful answers fixed and changing which prompt received credit gained 14.86 points directly but lost 5.14 after a schema-triggered retry. In the sequential follow-up the retry contrast was about **+0.89**. A separate [SQL comparison](../notes/439_results.md) found that varying retrieval across calls added 3.92 points after direct training and 0.55 after training with examples. Test when assistance changes value, including when the reversal disappears.
4. **The history can matter separately from the weights.** [Study 1118](../notes/1118_pilot.md) crossed two starting checkpoints with two newly collected success logs. The average log effect was +10.64 points on joint map success, while the starting-weight effect was −2.86. In [Study 1142](../notes/1142_pilot.md), a preference survived a second log of successes in 19 of 20 directed pairs. Its 12.15-point mean was asymmetric, with 1.98 and 22.33 points in the two directions. Coverage can change, and the pairs share models and tasks.

## The experiment I would prioritize

**Separate the quality of a helper from the quality of the experience it produces.** Measure a collector's current success and a fresh learner's later success on different tasks under the same evaluation conditions.

| Stage | Change | Hold fixed | Readout |
|---|---|---|---|
| Collect | Base versus stronger memory or controller, varied separately | Initial model, training tasks, observable feedback and total budget | Current task completion, interventions, usable successes and cost |
| Teach | Replay as observed versus practice with reduced assistance | Within each log, same answers, order, per-task credit and updates wherever both contexts support the action | Unaided success on new goals and retention after later waves |
| Exchange | Swap weights, memory bank and controller independently | Same task starts, action limits, available information and evaluation rules | Whole-task success, recoveries, newly introduced failures and cost |
| Transmit | Train a fresh recipient from each collector's successes | Recipient initialization, learner recipe and evaluation support | Which collector produces the better teacher, including across model families? |

Report two distinct comparisons. **All incoming tasks** estimate the total effect of deploying each collection policy, including differences in what it solves. **Common successful tasks** help isolate training credit when both contexts support the same answer. Report the overlap rate. Conditioning on shared success changes the population. A drop after removing a helper alone cannot show that assistance impaired learning. The decisive evidence would be a stronger collector whose students perform worse on new tasks under the **same** support and resource budget.

## What should decide the next paper

* Put **Qwen and OLMo** through the full intervention as experimental models. Add a third family such as Llama or Gemma. Use standard academic datasets, interfaces and task metrics. The [benchmark plan](BENCHMARK_PLAN.md) proposes ALFWorld and AppWorld, with BFCL as a transfer and memory check. Use custom maps and adapted dialogue to investigate mechanisms.
* Treat the failures as design evidence. [BFCL next-action transfer](../notes/940_results.md) was +0.25 points with an interval spanning zero. [Six closed-loop pilot conditions](../notes/950_pilot.md) completed zero scripts. Establish a capable baseline with ordinary stopping and recovery before attributing a null result to learning.
* If stronger support helps both current and future agents, test which training rule preserves that benefit after support changes. If the reversal replicates across families on native outcomes, lead with it. If only the constructed tasks move, preserve the finding at that scope and reconsider the central claim.
* Keep the [prior evaluation boundaries](README.md#data-boundaries) and [unfinished comparisons](PAUSE.md) visible. The original confirmation applies to its own claims. This memo records a research opportunity, without launching work or locking a protocol.
