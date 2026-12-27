# Replay reliance paper: roadmap to a spotlight

Dec 21, 2026 · @Shrenik

## Executive summary

The draft has a real finding and unusually careful causal design. As written, it is a solid Findings paper about a contrived replay protocol. To reach spotlight level, it should become **the paper that explains why agents get locked into the harness they were trained in**. It needs a general theory, evidence that the effect arises on its own in RL and self-improvement, and an audit of released agents.

**Reframed thesis:** training contexts install a display-conditioned prior over an agent’s actions. Assisted evaluation hides it, self-improvement can amplify it, and a small balanced archive can measure and remove much of it.

The six highest-leverage moves, in order:

1. **Generalize the claim into a theory of scaffold-conditioned priors** with identification, additivity, archive-consistency and self-reinforcement results (Big swing 1).
2. **Show natural emergence** in memory- and skill-augmented agentic RL, skill-withdrawal curricula and multi-round self-training, with reliance *growing* over rounds as the signature figure (Big swing 2).
3. **Audit 15–25 released agents**, and test whether part of the documented cross-scaffold collapse in open SWE agents is an additive, removable prior (Big swing 3).
4. **Move to current models and real benchmarks**: a Qwen3.5 scaling ladder from 0.8B to 27B, Olmo 3 at 32B, and EvoHarnessBench, MCP-Atlas, TaskBench and SWE-bench under several scaffolds.
5. **Position against the 2026 neighbors.** Factorized Skill Memory already claims “access fails, execution survives.” Batch Calibration and label-shift EM make prior correction familiar. Our novelty is association at fixed marginals, the theory and the scale of evidence.
6. **Rewrite for one takeaway.** One thesis sentence, one Figure 1, honest claims and a 15-page appendix.

If only part of this is feasible, do 2, 3 and 6 first. They change what the paper *is*. The rest makes it harder to reject.

## Competitive landscape

The space moved fast in 2026, and several papers now sit right next to ours. The draft’s core empirical claim (replay pairing creates hidden reliance) is still unclaimed. But the access-vs-execution split, harness-induced forgetting and calibration remedies are each partly taken. Reviewers will read us against the papers below.

| Paper | What it claims | Overlap with us | What it forces us to do |
| --- | --- | --- | --- |
| [Factorized Skill Memory (Qiu et al., 2026)](https://arxiv.org/pdf/2610.15492) | Sequential skill internalization fails first at request-side access, then at execution. Fixes it with a plastic address memory over frozen per-stage LoRA executors. Qwen3-8B on 100 TaskBench skills. | Very high. Their “Address–Execution hierarchy” is close to our “prior shift with intact discrimination and arguments.” | Cite it prominently and contrast it. We show access loss caused by *display association* at fixed marginals, they show it caused by *sequential training*. Run FSM as a baseline, and evaluate on TaskBench. |
| [EvoHarnessBench (Ke et al., 2026)](https://huggingface.co/papers/2609.04280) | Non-stationarity is placed in the harness itself (tools, skills, agents). Finds harness-induced forgetting. 17 streams, 802 tasks, 520 tools. | High. The same phenomenon class, measured as a benchmark without a mechanism. | Run on it. Our mechanism should *explain* part of their harness-induced forgetting, and our remedy should reduce it. That turns their benchmark into our evidence. |
| [Are Self-Evolving Agents Continual Learners? (2026)](https://arxiv.org/pdf/2610.25858) | GEPA, ReasoningBank and Meta-Harness trade stability for plasticity on BIRD, BFCL and ScienceWorld streams. Weights stay frozen. | Medium. A non-parametric counterpart that reports “retrieval collision.” | Extend our analysis to frozen-weight harness evolution, where the “prior” lives in the prompt rather than the weights. |
| [Batch Calibration (Zhou et al., ICLR 2024)](https://arxiv.org/pdf/2309.17249) | Estimates contextual bias by marginalizing over a batch of inputs. Zero-shot and inference-only. | High. Our BATCH-PMD is essentially BC. | Name it as BC. Add label-shift-aware estimators (EM, BBSE) as transductive baselines, so the traffic-skew result is not seen as a strawman. |
| [Self-Distillation Fine-Tuning (Shenfeld et al., ICML 2026 spotlight)](https://arxiv.org/abs/2601.19897) | A demonstration-conditioned model acts as its own teacher, giving on-policy updates and much less forgetting. | Medium-high. It uses the *assisted* model as teacher for the *unaided* model, which directly targets the reliance gap. | Add SDFT as a training-time remedy baseline. Test whether on-policy distillation removes the display prior entirely. |
| [Experience replay for LLM RL (Arnal et al., ICML 2026)](https://proceedings.mlr.press/v306/arnal26a.html); [Freshness-aware PER (2026)](https://arxiv.org/abs/2604.16918) | Replay buffers are becoming standard in LLM RL because rollout generation dominates compute. | Medium. Supplies motivation, since replay is now mainstream. | Show the effect inside a modern async-RL replay buffer, not only in SFT rehearsal. |
| [Skill internalization RL (SKILL0, SkillC, Skill0.5)](https://arxiv.org/pdf/2605.27899.pdf) | Agents train with skills in context and withdraw them on a curriculum. They report with-skill vs. without-skill success gaps. | Medium. These methods manipulate exactly the display–skill association we study. | Recast their curricula as display-pairing schedules, and predict their failure cases with our theory. |
| [ACE (Zhang et al., ICLR 2026)](https://arxiv.org/abs/2510.04618) | Evolving playbooks as context, strong on AppWorld. | Low-medium. A strong harness whose contents co-evolve with the agent’s successes. | Use as a realistic “evolving aid” source on AppWorld. |

Two consequences follow. First, the novelty claim must sharpen to *association at fixed marginals*, because “access fails but execution survives” alone is now Qiu et al.’s headline. Second, the remedy section cannot stand on prior correction alone. Batch Calibration, logit adjustment and label-shift estimation are mature, so the contribution has to be the diagnosis, the theory and the scale of evidence.

## Big swing 1: a general theory of scaffold-conditioned priors

The draft explains one effect on one protocol. A spotlight paper should state a general law and show the paper’s experiments as instances of it. The law: **whenever training contexts carry features that covary with targets, the model learns a context-conditioned prior over its action vocabulary, and assisted evaluation hides it.** Replay pairing, stale tool lists, success-filtered self-training, skill-withdrawal curricula and single-scaffold fine-tuning are all cases of this one law.

What the theory section should prove or derive:

1. **Identification at fixed marginals.** Generalize Eq. 1 to any number of aids and any display set. Show that only the skill×display interaction gradients survive matched marginals, and that this interaction is what assisted metrics cannot see. State it as a proposition with a clean corollary: any schedule with zero record-level sign correlation has zero first-order prior drift.
2. **Why the shift is additive in logit space.** Derive it in a log-linear (softmax regression) or linearized-network model. The interaction gradient projects mainly onto the unembedding rows of the skill tokens, conditioned on display features. Then test the prediction mechanistically. Measure how much of the shift lives in the LM head and the final-layer residual direction versus earlier layers. Use activation patching between complementary fits.
3. **Exactness of archive calibration.** Under a label-shift assumption, p(x | k, d) stays fixed while p(k | d) drifts. Show that Eq. 4 recovers the true offset when the archive is balanced, and bound the error when the archive is imbalanced or memorized. This turns ARCH-PMD from a heuristic into a consistent estimator, and it says when it fails.
4. **Optimal schedules.** Turn the alternation bound (Eq. 7) into a theorem about schedules. Characterize which replay schedules minimize the worst-display loss under a fixed token budget. Then show the experimental ranking (Tool < Record < Opposite < Fresh ≈ Alternate) matches the theory.
5. **Self-reinforcement dynamics.** Model self-training as a map from the current display prior to next round’s success-filtered archive (Eq. 8 already gives one step). Show the fixed points. Under what conditions does reliance *grow* across rounds? This is the most exciting prediction, because it says self-improving agents can drift toward scaffold lock-in without anyone forcing a pairing.

Connect it to the multimodal literature. “Modality competition” ([Huang et al., 2022](https://arxiv.org/abs/2203.12221)) and the theory of unimodal bias in deep linear networks ([Zhang, Latham & Saxe, 2023](https://arxiv.org/pdf/2312.00935v1.pdf)) are the closest formal analogues. Each prompt aid is a “modality,” and the target can be reached through more than one route. Borrowing that framing gives reviewers a familiar anchor, and it lets us say something new: the competition here is over *which co-occurring aids carry credit*, not which input dominates.

Add **scaling curves** for the law. Plot the gap against model size (1B to 70B), LoRA rank versus full fine-tuning, replay passes, archive size and number of skills K. One clean figure of “reliance vs. scale” will be cited far more than any single table. It also answers the first question every reviewer asks: does this go away with bigger models?

## Big swing 2: show the effect where it arises naturally, in RL and self-improvement loops

The weakest point of the draft is that the large gaps need a forced, persistent pairing. The strongest version of the paper shows that **modern agent training creates the association on its own**, then measures the damage. Three settings do this naturally, and each is now mainstream.

1. **Memory- and skill-augmented agentic RL.** A wave of 2026 methods trains agents with GRPO while a skill bank or memory is retrieved into context: [SkillRL](https://arxiv.org/html/2602.08234), [D2Skill](https://arxiv.org/pdf/2603.28716), [SkillGraph](https://arxiv.org/pdf/2605.12039), [STRIDE](https://arxiv.org/pdf/2611.28907), MemRL and Mem0+GRPO. Retrieval quality differs across task families, so retrieved help is *already* correlated with skill identity. Prediction: these agents carry display-conditioned priors, and their reported skill-free numbers understate the problem. Run our double-difference decomposition on their released checkpoints or reproductions (ALFWorld, WebShop, Search-QA with Qwen2.5-7B and Qwen3-4B, the standard setup).
2. **Skill-withdrawal curricula.** [SKILL0](https://arxiv.org/html/2604.02268v1) starts with full skill context and withdraws it progressively, and SkillC and Skill0.5 refine the schedule. Each curriculum is a display-pairing schedule over time. Our theory should predict which skills stay dependent after withdrawal, and ARCH-PMD should recover them. If the theory explains their failure cases, we have absorbed a whole subfield.
3. **Self-improvement with success filtering.** Show the rich-get-richer dynamic from Big swing 1 empirically. Run 5–10 rounds of verified self-training or online RL with an evolving memory (ReasoningBank- or ACE-style) and track reliance per round. A figure of reliance *growing* while assisted accuracy rises would be the paper’s signature result.

Also put the effect inside an **async RL replay buffer**. Replay is moving into LLM RL because rollouts dominate compute. [Arnal et al. (ICML 2026)](https://proceedings.mlr.press/v306/arnal26a.html) report up to about 40% compute savings, and [freshness-aware PER](https://arxiv.org/abs/2604.16918) is the first working prioritized replay for LLMs. Prioritized replay is a selection mechanism. If priority correlates with which aids were present when a rollout succeeded, replay will build display priors. That is a concrete, timely warning for a fast-growing practice.

Add **on-policy training remedies** beside the post-hoc ones. [Self-Distillation Fine-Tuning](https://arxiv.org/abs/2601.19897) uses the demonstration-conditioned model as teacher for the unconditioned student, which targets the reliance gap directly. Two outcomes are both publishable. If SDFT removes the prior, our theory explains *why* on-policy methods forget less. If it does not, we have found a failure mode of the most prominent continual-learning method of 2026.

The multi-turn “boundary” result (+1.16 points) should be reworked, not just reported. Either show that RL-trained multi-turn agents carry larger priors than SFT agents, or measure the prior on the *first* action and its downstream cost in steps and tokens. Recovery after a biased first turn still costs compute, which matters for deployed agents.

## Big swing 3: audit released agents and explain scaffold lock-in

The highest-impact move is to leave the lab setup and show the prior in models people already use. The field now has a named, unsolved problem that our mechanism may partly explain: **scaffold or harness lock-in.**

- [DCAS (Thangarajah, Chen & Hassan, ASE 2026)](https://arxiv.org/abs/2608.06113) reports that open SWE-agent models fine-tuned on OpenHands trajectories degrade under other CLI scaffolds, while base models do not. Secondary coverage cites SWE-Lego-Qwen3-32B falling from 52.6% under OpenHands to 8.4% under OpenCode on SWE-bench Verified ([summary](https://www.developersdigest.tech/blog/dcas-cli-scaffold-planning-transfer)). Verify these numbers against the paper before citing them, since the summary is internally inconsistent.
- An industry report says poolside lists **harness overfitting** as an open limitation of Laguna S 2.1, and now rolls out RL prompts across several harnesses ([coverage](https://www.digitalapplied.com/blog/harness-co-training-models-trained-inside-agents)).
- [Hammer (ICLR 2025)](https://arxiv.org/html/2410.04587v2) found function-calling models misled by specific naming conventions, with large swings across benchmarks. That is a display prior under another name.
- Position papers argue harness variance exceeds model variance ([Stop Comparing LLM Agents Without Disclosing the Harness](https://arxiv.org/html/2605.23950), [The Scaffold Effect in Coding Agents](https://icml.cc/virtual/2026/82739)). None gives a mechanism.

**The proposed audit** (a standalone contribution, and the part most likely to be cited):

1. Collect 15–25 open agent checkpoints with their base models: function-calling fine-tunes (xLAM-2, ToolACE-2, Hammer-2.x, Granite, Qwen3.5-based tool models), SWE agents (SWE-Lego, OpenHands-LM, Qwen3-Coder) and RL-trained web or embodied agents.
2. Apply a fixed **display perturbation suite**: tool-list presence, order and format (JSON vs. XML vs. Python signatures), retrieved demonstrations on or off, system-prompt scaffold A vs. B.
3. Apply our decompositions to each model (double-difference discrimination, additive-offset variance share, argument accuracy given the correct tool). Report what fraction of each model’s cross-display drop is an additive prior. Include the base model as a control.
4. Apply ARCH-PMD using a balanced slice of each model’s *public training data* as the archive (xLAM-60k, ToolACE and SWE-Gym trajectories all exist). Report how much cross-harness performance comes back without retraining.

The headline we want: “Across N released agents, X% of the cross-scaffold drop is an additive display prior, and archive calibration recovers Y points with no retraining.” Even a partial yes (one-step tool choice recovers, long-horizon planning does not) is a strong, honest result. It also gives the paper a practical artifact: a reliance audit tool that model developers can run before release.

For coding agents, the skill vocabulary is the set of editor and shell actions, which is finite per scaffold. Calibrate the first action and the action-type distribution, then measure SWE-bench Verified resolve rate under a foreign scaffold. If even 5–10 points of a 40-point drop come back, that is a headline result.

## Benchmarks and environments to add

STE plus a single-decision ALFWorld controller will read as a toy setup in 2027. Keep both as the clean causal testbed, then add environments the community already ranks on. Aim for at least one per row group below.

| Benchmark | Why it matters for us | What to measure | Priority |
| --- | --- | --- | --- |
| [EvoHarnessBench](https://huggingface.co/papers/2609.04280) | 17 streams, 802 tasks and 520 tools, with the harness itself evolving. It reports harness-induced forgetting without a mechanism. | Share of their forgetting explained by display priors, and recovery with ARCH-PMD. | Must |
| TaskBench (as used by [FSM](https://arxiv.org/pdf/2610.15492)) | Direct head-to-head with the closest competitor on its own benchmark. | Gap, routing accuracy and exact match against FSM and Replay. | Must |
| [MCP-Atlas](https://scale.com/leaderboard/mcp_atlas) | 36 real MCP servers and 220 tools, with controlled tool exposure and distractors. That is exactly the list display we manipulate. | Prior shift under tool-surface changes, end-to-end pass rate. | Must |
| [τ²-bench](https://openrouter.ai/benchmarks/tau2-bench-airline) | Policy-following agents with simulated users, graded on live trajectories. Hard to game. | Whether policy documents act as an aid that creates reliance. | High |
| AppWorld | Multi-app API tasks, where [ACE](https://arxiv.org/abs/2510.04618) uses evolving playbooks as the aid. | Reliance on the playbook after weight updates. | High |
| ALFWorld + WebShop (full multi-turn, verl-agent style) | The standard testbed for memory- and skill-augmented RL (SkillRL, SKILL0, D2Skill). | Skill-free vs. skill-augmented success, and per-skill priors in released RL agents. | High |
| SWE-bench Verified under 2–4 scaffolds | Scaffold lock-in is a live, named problem ([DCAS](https://arxiv.org/abs/2608.06113)). | Cross-scaffold resolve rate before and after calibration. | High (Big swing 3) |
| [BFCL v4](https://gorilla.cs.berkeley.edu/leaderboard) | The most cited tool-call board, so reviewers expect it. Note that an [Epoch AI review](https://epoch.ai/benchmarks/berkeley-function-calling-leaderboard/review) rates it “flawed” for answer-key rigidity. | Display perturbation suite on single- and multi-turn calls. | Medium |
| [ContinualSkillBench](https://arxiv.org/pdf/2608.03874), [CL-Bench](https://arxiv.org/html/2606.05661v1), AgentCL | Newer continual-agent benchmarks that reviewers in this area will know. | One headline number each, to show the effect is not STE-specific. | Medium |

Two design notes. First, keep the **matched-marginal protocol** as the gold-standard causal test on every new benchmark where it fits, even on a subset. That is our methodological signature. Second, replace offline exact-match as the main metric wherever a live executor exists, and keep exact-match as the diagnostic. Reviewers in 2026 trust executed outcomes more than string matches.

## Models and scale

OLMo 2 at 1B to 13B with rank-8 LoRA is two generations behind what reviewers now expect. Our closest competitor already uses Qwen3-8B with rank-16 LoRA ([FSM](https://arxiv.org/pdf/2610.15492)). Move the main grid to current open families and add one full fine-tuning run at the top.

| Role | Models | Why |
| --- | --- | --- |
| Main scaling ladder (one architecture) | Qwen3.5 dense: 0.8B, 2B, 4B, 9B, 27B ([small models](https://artificialanalysis.ai/articles/qwen3-5-small-models), [27B](https://rits.shanghai.nyu.edu/ai/qwen-3-5-medium-series-frontier-ai-that-fits-on-your-gpu/)) | Five sizes with a shared architecture under Apache 2.0. Gives the clean “reliance vs. scale” curve. |
| Fully open replication | [Olmo 3 / 3.1](https://allenai.org/blog/olmo3) 7B and 32B | Full data and intermediate checkpoints. Lets us test whether the prior depends on post-training stage, and keeps continuity with the OLMo 2 results. |
| MoE check | Qwen3.5-35B-A3B | Does sparse routing localize display priors in experts? A cheap but interesting probe. |
| Second family | One of Llama, Gemma or Mistral at about 8B and 27–32B | Rules out a Qwen-specific artifact. |
| Reasoning models | Olmo 3-Think 7B or Qwen3.5 in thinking mode | Does explicit reasoning before the tool call reduce the prior or rationalize it? A new, quotable result either way. |
| Audit targets (Big swing 3) | xLAM-2, ToolACE-2, Hammer-2.x, SWE-Lego, Qwen3-Coder, RL agents from SkillRL and SKILL0 | Models people actually deploy. |

Training regimes to cover:

- LoRA rank 8, 64 and 256, plus full fine-tuning at 9B. Reviewers will ask whether low-rank adapters cause the additive-prior form.
- SFT replay vs. GRPO with a replay buffer vs. SDFT, all at 9B on the same stream.
- At least three real seeds for every headline cell. The draft’s “three complementary pairs” are assignments, not seeds, and Appendix K says so.

Frontier API models cannot be fine-tuned this way, but they can be audited for display priors through logprobs or forced-choice probing on the perturbation suite. One paragraph showing that a frontier model also has a measurable tool-list-order prior would widen the audience a lot.

## Method upgrades and baselines

The remedies are useful but read as standard prior correction. Upgrade them in three directions, and surround them with the baselines a calibration-literate reviewer will expect.

**Upgrade 1: from a finite skill vocabulary to open action spaces.** ARCH-PMD needs an enumerable set of skill names. Generalize it to step-level calibration for multi-turn agents, where each decision has a finite action set (editor commands, ALFWorld admissible actions, web clicks). Then offer a decoding variant for open text that contrasts the model under the actual display with the model under a neutral display. This is closer to context-aware or contrastive decoding, but the contrast comes from the archive.

**Upgrade 2: amortized calibration for unseen displays.** The current offset is fit per display. Real harnesses produce new displays all the time, such as a new tool list or a new retrieved set. Fit a small function that maps display features to the offset vector, trained on the archive under many sampled displays. That gives zero-shot calibration for harness changes never seen before, which is the scenario EvoHarnessBench tests.

**Upgrade 3: prevention at training time, from the theory.** Eq. 1 says drift comes from record-level sign correlation with interaction gradients. Turn that into two training methods:

1. A display-balanced replay sampler with a provable zero-correlation guarantee, for any number of aids.
2. An interaction-gradient penalty that discourages alignment between ∇γ\_i and the skill head. Compare it with SDFT and simple randomization.

Also add a **reliance monitor**: the archive double-difference score, computed in seconds at each checkpoint. Show it predicts the final unaided gap early in training. A cheap early warning is something practitioners will adopt.

**Baselines to add** (each one closes off a predictable reviewer objection):

| Baseline | Objection it answers |
| --- | --- |
| [Batch Calibration](https://arxiv.org/pdf/2309.17249) (rename BATCH-PMD to BC) | “Your transductive baseline is just BC.” |
| [EM with bias-corrected calibration](https://arxiv.org/pdf/1901.06852v3), BBSE | “BC assumes uniform demand. A real label-shift estimator would not collapse under Zipfian traffic.” |
| PMI-DC / surface-form competition, domain-context calibration | “Other content-free estimators exist besides N/A.” |
| Classifier re-training on balanced data (Kang et al., 2020) | “ARCH-HEAD is just cRT.” Show where argument masking adds something. |
| 50-step randomized re-rehearsal on the archive | “If you have the archive, just retrain with random pairing.” |
| [SDFT](https://arxiv.org/abs/2601.19897) | “On-policy methods already solve forgetting.” |
| [FSM](https://arxiv.org/pdf/2610.15492) | “Address/execution factorization already fixes access loss.” |

Finally, fix the result that looks too good. In Table 3, ARCH-HEAD (0.00) and ARCH-PMD (+0.82) end up *below* the oracle-tool-prefix gap (+1.75), and ARCH-PMD’s unaided gap stays at +5.32. Report the gap restricted to correct-tool calls, explain the offsetting errors, and stop claiming “100% removal” where the oracle itself leaves a residual.

## Rigor, reporting and presentation

Spotlight papers are remembered for one figure and one sentence. The draft has dozens of good results and no single takeaway. These fixes cost little compute and change how the paper reads.

**Restructure the story.**

1. One thesis sentence on page 1, for example: *“Agents learn which help to expect, not only what to do: training contexts install a removable, display-conditioned prior over skills that assisted evaluation cannot see.”*
2. A Figure 1 that carries the whole paper. Left, the matched-marginal design. Middle, the gap hidden under full assistance. Right, the gap appearing naturally in self-training or RL and growing over rounds.
3. Main text in four parts: phenomenon, theory, the phenomenon in the wild (RL, self-training, released agents), remedies. Move STE details to a setup paragraph.
4. Cut the appendix from 32 pages to about 15. Drop or merge sections G, H, M, N, S, T, V, W and Y unless the main text cites them. Use one notation throughout: pick “aid” or “display,” “skill” or “procedure,” “list” or “menu.”

**Fix claims that a careful reviewer will catch.**

- Report the order-only additive share (55.1–58.8%) in the abstract beside the 84–99.7% figures, or explain why it differs.
- Put CIs on the spillover estimates and replace “strictly skill-local (76–180×)” with “predominantly local,” since the ratio over near-zero denominators is unstable. The stated range also does not match the table (7.64 / 0.01 ≈ 764×).
- Drop “zero labels” for ARCH-HEAD, which trains on archived skill names.
- Report the discrimination test on *assigned* tool pairs, not only against the 13 untouched arrival tools, and add a positive control showing the metric can move.
- Report the gradient-cosine forecast and the retrieval-hit-frequency predictor together, with equal emphasis.
- Fix small inconsistencies: §2 cites “50.00% vs. 49.94%” for full assistance, where Table 1 has 50.00 vs. 50.00. The “85–97% of 14 gaps” range excludes the Ordinary-ST row at 98%.

**Reproducibility package.** Release code, the matched-marginal training harness, all adapters, archives and the display perturbation suite. Register the preregistration on OSF and link it anonymously. A reusable “reliance audit” library is what makes other groups cite and build on the work.

**Statistics.** Use real seeds for all headline numbers, a mixed-effects model over tools, seeds and assignments for the main contrasts, and equivalence tests (TOST) wherever we claim a gap is removed. “CI includes zero” is not evidence of removal.

## Prioritized plan and gates

The plan runs about 14 weeks with overlapping phases, and three gates decide how the story is framed. Each gate has a fallback, so no single negative result sinks the paper.

*Diagram: Three gates decide how far the paper scales up (roadmap · 5 phases, 3 go/no-go gates)*

Proposed plan, weeks from the start of the push; phases overlap\
Phase 0: Fix · Weeks 1 to 2 · Fix the overclaims and inconsistencies flagged in review · Add BC, label-shift EM, cRT, SDFT and FSM baselines · Rerun headline cells with three real seeds\
Phase 1: Scale + theory · Weeks 2 to 6 · Qwen3.5 ladder 0.8B to 27B, Olmo 3 32B, LoRA ranks vs. full FT · Theory: identification, additivity, archive consistency · Head-to-head with FSM on TaskBench; run EvoHarnessBench\
Gate A: does the gap persist at 27B? If not, lead with RL amplification.\
Phase 2: Emergence · Weeks 4 to 10 · Skill- and memory-augmented GRPO on ALFWorld and WebShop · Withdrawal curricula (SKILL0-style) and async RL replay · 5 to 10 self-training rounds, reliance tracked per round\
Gate B: does reliance grow over rounds? If not, lead with the audit.\
Phase 3: Audit · Weeks 6 to 12 · 15 to 25 released agents under a display perturbation suite · Archive calibration from each model's public training data · SWE-bench Verified under 2 to 4 scaffolds\
Gate C: is the additive share large in most audited agents? If not, report it as a limit.\
Phase 4: Write · Weeks 12 to 14 · One thesis, one Figure 1, a 15-page appendix · Release harness, adapters, audit library, OSF preregistration

Gate A protects against the most common reviewer question, whether bigger models outgrow the effect. Gate B decides whether the lead result is natural emergence. Gate C decides whether the audit is a headline or a limits section.

| Workstream | Tier | Rough compute (approximate) |
| --- | --- | --- |
| Phase 0 fixes and baselines | Must | Small: reuses existing fits |
| Scaling ladder to 27B, plus Olmo 3 32B | Must | Moderate: LoRA runs, one full fine-tune at 9B |
| Natural emergence in RL and self-training | Must | Largest: GRPO with environments, multiple rounds |
| Audit of released agents | Must | Moderate: inference only, plus calibration |
| TaskBench, EvoHarnessBench, MCP-Atlas | Should | Moderate |
| SWE-bench under several scaffolds | Should | High: long agent rollouts |
| Amortized calibration, interaction-gradient penalty | Could | Small to moderate |
| Frontier-model logprob probe | Could | API cost only |

The compute column is a relative guess, not a measured estimate. Size it against your cluster before committing.

## Sources

Pages opened for this roadmap. Numbers taken from secondary coverage are flagged in the text and should be checked against the original papers.

- [Factorized Skill Memory (Qiu et al., 2026)](https://arxiv.org/pdf/2610.15492)
- [EvoHarnessBench (Ke et al., 2026)](https://huggingface.co/papers/2609.04280)
- [Are Self-Evolving Agents Continual Learners? (2026)](https://arxiv.org/pdf/2610.25858)
- [Batch Calibration (Zhou et al., ICLR 2024)](https://arxiv.org/pdf/2309.17249)
- [EM with bias-corrected calibration for label shift (Alexandari et al.)](https://arxiv.org/pdf/1901.06852v3)
- [Self-Distillation Enables Continual Learning (Shenfeld et al., 2026)](https://arxiv.org/abs/2601.19897)
- [Efficient RL Training for LLMs with Experience Replay (Arnal et al., ICML 2026)](https://proceedings.mlr.press/v306/arnal26a.html)
- [Freshness-Aware Prioritized Experience Replay (2026)](https://arxiv.org/abs/2604.16918)
- [Agentic Context Engineering (Zhang et al., ICLR 2026)](https://arxiv.org/abs/2510.04618)
- [SKILL0 (Lu et al., 2026)](https://arxiv.org/html/2604.02268v1), [SkillC](https://arxiv.org/pdf/2605.27899.pdf), [SkillRL](https://arxiv.org/html/2602.08234), [D2Skill](https://arxiv.org/pdf/2603.28716), [SkillGraph](https://arxiv.org/pdf/2605.12039), [STRIDE](https://arxiv.org/pdf/2611.28907)
- [DCAS (Thangarajah, Chen & Hassan, 2026)](https://arxiv.org/abs/2608.06113) and [secondary summary of its numbers](https://www.developersdigest.tech/blog/dcas-cli-scaffold-planning-transfer)
- [Harness co-training coverage (poolside harness overfitting)](https://www.digitalapplied.com/blog/harness-co-training-models-trained-inside-agents)
- [Stop Comparing LLM Agents Without Disclosing the Harness (2026)](https://arxiv.org/html/2605.23950), [The Scaffold Effect in Coding Agents (ICML 2026)](https://icml.cc/virtual/2026/82739)
- [Hammer (ICLR 2025)](https://arxiv.org/html/2410.04587v2), [xLAM](https://arxiv.org/pdf/2409.03215)
- [Modality Competition (Huang et al., 2022)](https://arxiv.org/abs/2203.12221), [A Theory of Unimodal Bias (Zhang, Latham & Saxe, 2023)](https://arxiv.org/pdf/2312.00935v1.pdf)
- [MCP-Atlas](https://scale.com/leaderboard/mcp_atlas), [τ²-bench Airline](https://openrouter.ai/benchmarks/tau2-bench-airline), [BFCL](https://gorilla.cs.berkeley.edu/leaderboard), [Epoch AI review of BFCL v4](https://epoch.ai/benchmarks/berkeley-function-calling-leaderboard/review)
- [ContinualSkillBench](https://arxiv.org/pdf/2608.03874), [Continual Learning Bench](https://arxiv.org/html/2606.05661v1)
- [Qwen3.5 small models](https://artificialanalysis.ai/articles/qwen3-5-small-models), [Qwen3.5 medium series](https://rits.shanghai.nyu.edu/ai/qwen-3-5-medium-series-frontier-ai-that-fits-on-your-gpu/), [Olmo 3](https://allenai.org/blog/olmo3)
