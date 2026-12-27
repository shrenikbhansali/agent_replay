# ICML review and research strategy

I read all 40 pages of the draft, including the appendices, checked the principal numerical claims, and investigated competing work through December 2026.

I've put together a more detailed, 12-page research plan with experimental designs, theoretical directions, competing methods, benchmark selection, model scaling, and a proposed manuscript structure.

**[Replay_Research_Plan.pdf](Replay_Research_Plan.pdf)**

## 1. My assessment of the current paper

Using the official ICML 2027 six-point review scale. [icml.cc](https://icml.cc/Conferences/2027/ReviewerInstructions?utm_source=chatgpt.com)

| Criterion | Current score | Assessment |
|---|---:|---|
| Soundness | 3/4 | Good |
| Originality | 3/4 | Good |
| Significance | 3/4 | Good |
| Presentation | 2/4 | Fair |
| **Overall** | **4/6** | **Weak accept** |
| Confidence | 4/5 | High |

I could see a reasonable reviewer giving this a 3 or a 5, depending on how much they value the controlled experimental design relative to the generality of the conclusions.

**I think there is a potentially exceptional paper underneath this first draft.** The current version establishes an interesting phenomenon with unusually extensive experimental controls. The opportunity is to turn that phenomenon into a more fundamental contribution to how we understand continual learning and agent self-improvement.

### What I find genuinely impressive

- The matched-batch intervention isolates a training effect while preserving marginal exposure, targets, and token multisets.
- The order-only experiment rules out several obvious alternative explanations.
- The single-tool interventions go considerably beyond conventional ablations.
- Recovering performance using a tiny existing archive is practically compelling.
- The combination of mechanistic investigation, behavioral interventions, and live execution is unusually comprehensive.

### What prevents me from scoring it higher

The strongest skeptical interpretation is that the authors deliberately construct a predictive shortcut, demonstrate that a neural network learns it, and subsequently correct the resulting classification bias.

That interpretation undersells the work, but the current experiments do not decisively defeat it.

A spotlight-caliber version should make that interpretation untenable.

---

## 2. The bigger scientific question

I would build the next version around this question.

> **When a continually learning agent appears to acquire or forget a capability, how much has its underlying ability changed, and how much has its ability to access that capability changed?**

This connects your work to several much larger research problems.

- Catastrophic forgetting and latent knowledge retention.
- Agent self-improvement and experience internalization.
- Reinforcement learning and capability acquisition.
- Model–harness co-evolution.
- Retrieval-augmented learning.
- Robustness under changing inference environments.

Your pairing experiment gives you an unusually clean experimental instrument for investigating these questions.

The research program should aim to establish five things.

1. Reliance emerges naturally during learning.
2. Its emergence is predictable.
3. Its mechanism can be identified through interventions.
4. It explains consequential errors in how researchers evaluate agent improvement.
5. It can be prevented or repaired under realistic deployment conditions.

That is a substantially more ambitious paper.

## 3. The competitive landscape

Several recent papers significantly raise the bar for your contribution.

| Competing work | What it establishes | Where you can go further |
|---|---|---|
| **Gu et al., ICML 2026** | Trajectory SFT induces interface reliance across 16 environments. [proceedings.mlr.press](https://proceedings.mlr.press/v306/gu26g.html?utm_source=chatgpt.com) | Identify which properties of training history create that reliance. |
| **BiasBusters, ICLR 2026** | Tool selection reflects metadata, position and prior exposure. [openreview.net](https://openreview.net/pdf/42b5c90351fef4c9a0ff4c90f48cc99040cb1b8f.pdf?utm_source=chatgpt.com#page=1) | Establish a predictive account under identical marginal exposure. |
| **Qiu et al., October 2026** | Distinguishes skill-addressing forgetting from skill-execution forgetting. [arxiv.org](https://arxiv.org/abs/2610.15492?utm_source=chatgpt.com) | Quantify and intervene on the mechanisms that produce addressing failures. |
| **CIPR, October 2026** | Cross-interface consistency training improves agent robustness. [arxiv.org](https://arxiv.org/abs/2610.20576?utm_source=chatgpt.com) | Establish when consistency helps and when it suppresses genuinely useful context. |
| **EvoHarnessBench, September 2026** | Harness expansion alone can produce substantial apparent forgetting. [mas-orchestra.salesforceresearch.ai](https://mas-orchestra.salesforceresearch.ai/evoharness/?utm_source=chatgpt.com) | Disentangle immediate harness difficulty from dependence acquired during learning. |
| **CoEvo-RSI, October 2026** | Jointly evolves models and harnesses using historical experience. [arxiv.org](https://arxiv.org/abs/2610.25078?utm_source=chatgpt.com) | Determine whether reported improvements survive changes to the harness. |

The October and September papers above are preprints.

**Qiu et al. and Gu et al. are particularly important competitors.** Both deserve substantial discussion in the main text.

There is also an originality issue with Arch-PMD. Equation 4 is closely related to established multiplicative probability adjustment under known class proportions. Its mathematical form has substantial precedent dating back at least to the 2019 *Shift Happens* paper. [5](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/former-websites/2019/downloads/paper/479.pdf?utm_source=chatgpt.com#page=5)

The interesting contribution is discovering why this correction works for replay-induced dependence, how far it generalizes, and how to estimate the appropriate correction under realistic conditions.

---

# 4. The five biggest research directions I would pursue

## Direction 1 — Demonstrate that ordinary self-improvement creates its own dependence

**This is my highest-priority experiment.**

Your current controlled intervention establishes that dependence *can* be created. Establish whether it emerges spontaneously in a realistic continual learning system.

Appendix H contains the beginning of a much more consequential result.

Suppose an agent receives demonstrations and tool lists independently. It subsequently stores only successful experiences. Even when the original distribution is independent, conditioning on success can induce correlations between the skill and the available assistance.

The agent then trains on those correlations.

The next generation may become more dependent on the conditions under which its predecessor succeeded.

That is a potentially important feedback mechanism in self-improving systems.

### Experiment

Start from a balanced checkpoint with no deliberately imposed association. Run 4–8 rounds of experience collection, verification, rehearsal, and evaluation.

Compare the following policies.

| Policy | Purpose |
|---|---|
| Frozen model | Isolate immediate harness effects |
| Ordinary success-only replay | Measure naturally emerging dependence |
| Randomized replay | Establish a simple prevention baseline |
| Marginal-preserving replay | Isolate the effect of joint exposure |
| Uniform replay | Measure the value of comprehensive coverage |
| CIPR-style consistency training | Compare with targeted robustness training |
| Outcome-reward RL | Test whether the mechanism extends beyond SFT |

Track how correlations in successful experiences predict subsequent model behavior.

The decisive result would be demonstrating that **independently allocated assistance becomes correlated with skills through success filtering, and that these correlations causally alter subsequent learning**.

Establish whether the effect amplifies, stabilizes, or decays. Any of those outcomes would be scientifically useful.

## Direction 2 — Develop a predictive theory of replay-induced reliance

Your current gradient decomposition is correct and useful. It does relatively little to predict the magnitude of the eventual behavioral effect.

There is an opportunity to derive a much stronger account.

Consider a continuous coupling strength \(r\), where \(r=0\) corresponds to balanced replay and \(r=1\) corresponds to persistent pairing.

Let \(a,b\in\{-1,+1\}\) represent the two aids, and let \(s_k\) denote the assignment of skill \(k\).

Construct the replay distribution through reweighting.

\[
P_r(x,k,a,b)
=
P_0(x,k,a,b)(1+r s_k ab)
\]

Under initially uniform display exposure, this preserves the marginal probability of each aid.

The corresponding change in conditional log odds between two skills with positive support is

\[
\Delta\log\frac{P(k\mid x,a,b)}
{P(j\mid x,a,b)}
=
ab(s_k-s_j)\operatorname{atanh}(r).
\]

This is a population-level identity under the stated construction. Whether finite neural networks trained with AdamW follow it is an empirical question.

It immediately suggests several falsifiable predictions.

- Oppositely assigned skills exhibit systematically different logit shifts.
- Equally assigned skills should show much smaller relative shifts.
- Dependence should vary predictably with coupling strength.
- Examples may conceal the effect by increasing decision margins.
- Reversing the association should produce measurable recovery dynamics.

Run a systematic sweep over coupling strength, replay duration, replay frequency, retrieval quality and model scale.

Then forecast the effects of unseen training interventions.

**A theory that predicts which skills will fail before the update is considerably more valuable than a retrospective correlation of 0.55.**

Your own retrieval-hit predictor currently achieves 0.661, so the mechanistic forecast has meaningful competition.

## Direction 3 — Establish what self-training actually improves

This is where I think you have the greatest opportunity to influence the wider ML community.

There is an active disagreement over whether reinforcement learning creates new capabilities or changes the probability of eliciting existing capabilities. Two NeurIPS 2025 papers reached substantially different conclusions, and recent agent-specific work extends this question to interaction depth and sampling budgets. [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2025/hash/537d5aa768c2d534016a4d06f87bc8fb-Abstract-Conference.html?utm_source=chatgpt.com)

Your setting provides something particularly valuable here. You can intervene separately on skill selection and skill execution.

### An important finding in your existing results

I recalculated the self-training improvements from Table 10 using consistent calibration on both sides of each comparison.

| Held-out STE 7B | Ordinary ST gain | Uniform ST gain |
|---|---:|---:|
| Overall, raw | +3.38 | +5.93 |
| Overall, calibrated | +3.08 | +4.67 |
| Unaided, raw | +3.49 | +8.15 |
| Unaided, calibrated | +2.36 | +3.58 |

This is more nuanced than the current conclusion suggests.

Ordinary self-training retains almost all its overall improvement after calibration. Uniform self-training shows much greater overlap with recoverable accessibility, particularly without assistance.

The central question becomes **which kinds of training improve which components of capability?**

### The experiment I would run

Take the pre-training and post-training checkpoints and independently interchange their tool selectors and argument generators.

| | Base executor | Trained executor |
|---|---|---|
| **Base selector** | Original performance | Execution improvement |
| **Trained selector** | Selection improvement | Final performance |

Repeat with calibrated selectors, oracle selectors, novel arguments, unfamiliar tool compositions, and live interaction.

This would allow you to quantify contributions from selection, execution and their interaction through explicit interventions.

Then extend the analysis across:

- Supervised fine-tuning.
- Verified self-training.
- Reinforcement learning with verifiable rewards.
- Context or skill distillation.
- Different sampling and interaction budgets.

The strongest possible result would explain why some training regimes primarily improve access while others genuinely improve conditional execution and compositional problem-solving.

That would substantially expand the paper's relevance beyond continual tool learning.

## Direction 4 — Demonstrate relevance in genuinely capable, multi-turn agents

Your current multi-turn results are the most concerning external-validity finding.

The approximately 20.8-point ALFWorld effect becomes a 2.85-point effect in multi-turn ALFWorld, and the pooled effect is only 1.16 points.

This deserves considerably more investigation.

I would add the following benchmark portfolio.

| Benchmark | What it tests | Priority |
|---|---|---|
| STE | Controlled causal identification | Essential |
| ALFWorld | Recovery and feedback mechanisms | Essential |
| **EnterpriseOps-Gym** | Stateful enterprise workflows, 1,150 tasks and 512 functional tools | **Essential** |
| **EvoHarnessBench** | Changing tool and skill inventories | **Essential** |
| APIGen / xLAM-60k | Large-scale selection across thousands of APIs | High |
| BFCL multi-turn | Missing tools, missing parameters and clarification | High |
| Toolathlon-GYM | Long-horizon, locally executable workflows | High |

EnterpriseOps-Gym is my strongest recommendation. Its stateful environment, SQL-based verification and consequential actions address several limitations of your current evaluation. EvoHarnessBench provides a relevant expansion protocol, although its EnterpriseOps-derived tasks should not be counted as an independent dataset replication. [proceedings.mlr.press](https://proceedings.mlr.press/v306/malay26a.html?utm_source=chatgpt.com)

APIGen supplies a useful scaling opportunity through its 3,673 APIs, while Toolathlon-GYM provides 503 locally executable workflows across 25 MCP servers. [Salesforce/xlam-function-calling-60k at main](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k/blob/main/README.md?utm_source=chatgpt.com)

### Investigate the multi-turn boundary directly

Hold the tasks and model fixed while varying:

- Number of available retries.
- Feedback informativeness.
- Action reversibility.
- Tool inventory size.
- Retrieval quality.
- Number of sequential decisions.

Measure first-action errors, recovery rates, additional inference cost, unintended state changes and eventual task completion.

A model that recovers from every error but requires twice as many actions still has a meaningful reliance problem.

You could turn the current weak multi-turn result into a general account of **when interactive feedback compensates for learned dependence**.

## Direction 5 — Develop a fundamentally stronger remedy

Arch-PMD currently assumes an enumerable skill vocabulary and a balanced calibration archive.

These assumptions become difficult to maintain in open-ended agent systems.

I would investigate a method that estimates **relative changes in skill preference from paired renderings of the same requests**, without requiring uniform traffic or complete archive coverage.

For example, compare the log odds of two available tools under equivalent interfaces, then subtract the corresponding comparison at an earlier checkpoint.

Estimate the learned interface-dependent preference from these differences.

A scalable version could fit relative offsets over a graph of co-occurring tools, allowing calibration over retrieved candidate sets without enumerating the entire registry.

This creates several interesting research problems.

- When are relative preferences identifiable?
- How much archive coverage is necessary?
- Can bias be estimated for rarely observed tools?
- Can corrections distinguish useful contextual evidence from spurious preferences?
- Can corrections be distilled into the model without damaging argument generation?

The PDF develops this proposal and its identifiability limitations in more detail.

This is the direction I would pursue if you want a substantial new algorithmic contribution alongside the scientific findings.

---

# 5. Model scaling

The current OLMo 2 and Zephyr results are useful for controlled studies. I would substantially modernize the model portfolio.

| Model | Role |
|---|---|
| OLMo 2 1B | Extensive mechanistic sweeps and full fine-tuning |
| OLMo 2 7B | Reproduction of existing findings |
| Qwen3.5-9B | Modern agent training experiments |
| **Qwen3.5-27B** | Primary stronger-model validation |
| **OLMo 3.1 32B Instruct** | Independent family replication |
| Qwen3.5-122B-A10B | Ambitious mixture-of-experts validation |

These checkpoints provide opportunities for within-family scaling, cross-family replication and architectural variation. [Hugging Face](https://huggingface.co/docs/transformers/main/model_doc/qwen3_5?utm_source=chatgpt.com)

I would also vary the adaptation regime.

- LoRA rank and target modules.
- Full fine-tuning on smaller models.
- Supervised versus reinforcement-based updates.
- Short and prolonged training.
- Native tool calling versus canonical prefix decoding.

Model scale alone will not resolve the central scientific concerns. Demonstrating the effect in a substantially stronger model using a genuinely different learning regime would be much more persuasive.

# 6. Technical weaknesses to resolve immediately

These are issues I would raise during peer review of the current draft.

| Current claim | Problem | Required improvement |
|---|---|---|
| Strict skill locality | Signed off-diagonal effects can cancel. | Report absolute effects, RMS effects, maximum spillover and full intervention matrices. |
| Intact discrimination | Pairwise accuracy against 13 arrival controls is near ceiling. | Evaluate hard negatives, sibling APIs and confusable earlier skills. |
| Semantic skill identity | Moving the same tokens across output positions leaves lexical identity unchanged. | Counterbalance aliases, names and semantic mappings. |
| Additive prior | Order-only experiments explain only 55–59% of interaction variance. | Test residual structure and competing low-rank explanations. |
| Complete gap removal | Signed aggregate gaps conceal residual display-specific effects. | Report absolute residuals and worst-display performance. |
| Pre-training forecast | Retrieval frequency currently predicts better. | Evaluate prospective predictions on unseen interventions. |
| Traffic invariance | Calibration offsets are traffic-independent by construction. | Test archive skew, changing conditional distributions and missing skills. |
| General self-improvement | Consistently calibrated comparisons retain substantial gains. | Directly decompose selection and execution improvements. |

There are also numerical reporting issues. For example, Table 5's order-only results imply absolute gap reductions of approximately 84.4% and 86.9%, inconsistent with the stated 91.8–100% range.

I would also explicitly distinguish the two-display assignment experiments from the four-display fixed-marginal experiments throughout the paper.

These issues are repairable, but they currently weaken confidence in the broader claims.

---

# 7. What the final paper should look like

My preferred working title would be:

**When Replay Changes Which Skills an Agent Can Use**

A more ambitious title, conditional on the proposed results, would be:

**What Do Self-Improving Agents Actually Learn? Separating Skill Acquisition from Skill Accessibility**

I would organize the paper as follows.

| Section | Scientific contribution |
|---|---|
| 1. Introduction | A failure of conventional agent improvement evaluation |
| 2. Controlled replay interventions | Establish the causal phenomenon |
| 3. Predictive theory | Explain its magnitude, direction and boundary conditions |
| 4. Endogenous emergence | Show how ordinary learning creates the dependence |
| 5. Capability decomposition | Separate selection, execution and recovery |
| 6. Prevention and repair | Establish scalable interventions |
| 7. Realistic agent evaluation | Validate under changing environments and strong models |

Keep the breadth of the experimental program. Give each component a specific role in answering the overarching question.

I would also release a reusable evaluation package that lets other researchers determine whether their own agent-training improvements survive calibration, interface changes, and controlled access interventions.

That could become one of the paper's most influential contributions.

## 8. My prioritization

Assuming ICML 2027, the abstract deadline is January 14 and the full-paper deadline is January 22. [icml.cc](https://icml.cc/Conferences/2027/Dates?utm_source=chatgpt.com)

Given the available time, I would prioritize the research effort as follows.

| Priority | Research investment | Potential impact |
|---|---|---|
| 1 | Natural emergence through success filtering | Exceptional |
| 2 | Capability decomposition across training regimes | Exceptional |
| 3 | Strong-model, stateful multi-turn validation | Very high |
| 4 | Predictive theory and dose-response experiments | Very high |
| 5 | Calibration under incomplete and evolving archives | Very high |
| 6 | Large-scale model and inventory experiments | High |
| 7 | Additional conventional ablations | Moderate |

## Final assessment

| Version | My prospective ICML rating |
|---|---|
| Current draft | **4/6 — Weak accept** |
| Current experiments with substantially improved rigor and presentation | 4–5/6 |
| Natural emergence, predictive mechanism and strong external validation | 5/6 — Accept |
| Successful capability decomposition and generalizable intervention across learning regimes | **Potential 6/6 — Strong accept** |

These are my research judgments, not predictions of acceptance or spotlight selection. I have not independently reproduced the experiments.

**If I were leading this research, I would bet most heavily on the intersection of Directions 1 and 3.** Establish that the process through which agents learn from their own successes can systematically change their access to existing capabilities, and develop a rigorous way to distinguish those changes from genuine capability acquisition.

That would give the paper a reason to be read by researchers working on self-improvement, RL, continual learning and agent evaluation, even if they never use your particular replay or calibration methods.