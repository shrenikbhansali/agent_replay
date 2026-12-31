# Strategy consultation: what the project has, and what the next cycle should do

## Candid grade of the current science

**Theory and identifiability: real but secondary.** The F_k weighting, the F2-only identifiability of opponent-averaged pair accuracy, the College Math construction, and the eleven-accuracy publication theorem are clean results. They prove that the usual report can mislead. They do not show that it often does.

**Primary empirical result: a well-executed null.** Full versus Pair gives −.57 [−1.44, .29]. Only twelve decisions differ, split six to six. The effective sample is twelve language-level decisions, not thousands of segments. Your intervals are conditional on the selection results, so even the joint interval understates decision uncertainty. Forecasting failed outright: the zero forecast beats shrinkage.

**The most important number is one you are treating as a control.** A fixed system chosen on selection grades scores 81.78. Every QE policy scores below that, including the hindsight-best judge per language (79.64). In this archive, the first-order decision is whether to rerank with a QE judge at all, not which judge-selection criterion to use. A paper about choosing judges that buries this will be read as answering the second-order question.

**Shy is a single case.** It was the only drop above ten points in 253 additions, and it was visible on selection before it was confirmed on assessment. The held-out confirmation is real, but it uses the same system, the same judges and the same year. It replicates one system's behavior, not a phenomenon.

The prior-work adjacency is close. Wrong-language outputs fooling QE metrics is known. A language-ID filter or a judge ensemble may remove the effect entirely. Neither appears among your baselines.

**Label theory: incremental.** Sarkar and Baichoo hold the single-curve law. You show no adaptive gain at J=6–8. Empirically there was no allocation breakthrough, and biased regression beats the principled designs. This is appendix material unless the estimation target changes.

**Overall.** As assembled today this is a thoughtful Findings or borderline main-track paper. It is not an oral. The parts are individually careful but point in different directions.

## Challenges to address regardless of direction

1. **Selection design.** Selection and assessment are document splits within the same year and roster. They test transfer across documents, not across time or roster change, which is the actual deployment risk. The addition experiment partly addresses this. Make roster and time shift the main axis.

2. **Overlap and contamination.**
   - QE judges such as MetricX may have trained on earlier WMT data or similar sources.
   - LLM judges such as GEMBA may share model families with candidate systems, creating self-preference.
   - Tabulate judge–system family overlap and training-data vintage, and report results with overlapping pairs excluded.

3. **Missing baselines.** Before any further mechanism claim, add all of these:
   - normalized-score judge ensembles (mean and median);
   - a language-ID or format filter followed by each judge;
   - fixed system with judge override only above a fitted margin;
   - reranking restricted to the top-m systems by selection grade.

   If ensembles or language-ID erase Shy, the mechanism section collapses into known knowledge. You need to learn that now.

4. **Statistical unit.** Report language-level sign tests and decision-level counts alongside weighted means. Treat "23 panels, 12 differing decisions" as the headline n. Use the joint resampling interval as primary.

5. **Anecdote control.** No sentence of the form "averaged criteria miss catastrophic risk" can rest on one system. You need several independent severe cases, natural or principled, that survive the baselines above.

## Recommended direction: decision audits from disagreement-targeted grades

The project already contains a unifying principle it has not exploited. To compare two deployment policies, you only need human grades where their selections differ. Your 56.6% statistic is an instance of this principle.

Your allocation study failed partly because the target was too hard: simultaneous contrasts across all judge pairs and all budgets. Real decisions are binary:
- rerank with judge j or use the fixed system;
- admit the entrant or not;
- switch judges or not.

For these decisions the disagreement mass is often concentrated. In the Shy case MetricX sends 85% of selections to one system graded 1.23, so roughly five grades would reveal the problem. Your no-grade minimax intervention failed, but a few targeted grades is a different and much stronger tool.

**Paper thesis.** Averaged agreement metrics, including Full, cannot certify a judge's deployment value. The identifiability theorems prove this, and the WMT nulls show the average case is mostly harmless. What matters is disagreement mass on the candidates actually deployed. A small, PPS-sampled audit of disagreement slots, with unbiased estimates and a decision-level lower bound, controls both the fixed-system question and the entrant tail at a cost of tens of grades.

This direction uses all of the following:
- the theory, for why reports underdetermine selection value;
- the null, for why average criteria don't matter much;
- the fixed-system finding, recast as a decision to audit rather than a defeat;
- Shy, as a motivating case rather than the evidence;
- the label machinery, now with a tractable target where theory predicts large savings.

**Required breadth.** The idea must hold in at least one setting beyond WMT:
- Reward-model best-of-n with verifiable grades, such as math correctness, where entrants are policy checkpoints optimized against particular reward models. This yields natural, non-synthetic exploitation entrants.
- WMT24 additions, run with the same locked protocol.
- The MQM panels.
- WMT26 as a prospective lock, if release timing and usage terms permit. Register the protocol before human grades are public. That is a design feature reviewers remember. Keep it off the critical path, because both availability and terms are uncertain.

## Strongest alternative: a reporting and identifiability paper

Lead with the F64 non-identifiability result, the eleven-accuracy theorem and the 246-of-247 sign certification. The prescription is "post full profiles; here is the minimal sufficient report." Follow with the WMT evidence, stated candidly:
- the identifiability gap rarely changes decisions on average;
- neither criterion beats a fixed system;
- tails exist.

This is lower risk and coherent. Its ceiling is a solid main-track paper with possible oral relevance if the writing is exceptional. Reviewers will object that the practical stakes are small, and your own results support that objection. Choose this path if the decisive test below fails.

## Decisive falsifiable test

Lock a protocol before opening any new archive. All other policies are evaluated under the same human-grade cap.

**Audit rule.** For every candidate decision (entrant addition, judge switch, or judge versus fixed system):
1. Buy b ≤ 32 grades on disagreement slots.
2. Sample them PPS by disagreement mass, using pivotal rounding.
3. Change the deployment only if the lower confidence bound on the gain is positive.

**Archives.** Run on at least three independent sources: WMT24 additions, MQM panels, a reward-model best-of-n study with checkpoint entrants, and WMT26 if available.

**Success requires all of the following:**
- **Tail detection.** The audit catches every severe loss (>10 points, or the domain-equivalent fixed before analysis) at ≥90% recall. Severe cases must appear in at least two archives other than WMT25.
- **Robust tail.** At least one severe case per archive is not prevented by language-ID or format filtering or by a judge ensemble.
- **Mean regret.** Audited mean regret is at most that of the best no-grade policy (incumbent Pair, ensemble, fixed system or hybrid), with a joint interval excluding a meaningful loss. Set that margin in advance, for example 0.5 points.
- **Efficiency.** Total grades are ≤10% of what uniform sampling needs to make the same decisions at the same error rate.

**Abandon this direction and write the reporting paper if:**
- no severe case beyond Shy appears across roughly 500 or more new additions; or
- filters or ensembles remove all severe cases; or
- the fixed-system-plus-override hybrid matches audited regret with zero grades.

## What would change my judgment

**Upward:**
- Recurring, filter-resistant severe failures in reward-model settings, which would tie the work to reward hacking, a high-salience topic.
- An audit that catches them with fewer than 30 grades each, without the mean-regret penalty your minimax rule suffered.
- A prospective WMT26 confirmation.

**Downward:**
- Ensembles erase Shy.
- The fixed-system advantage survives every hybrid, which would mean QE reranking across heterogeneous WMT systems is simply not worth deploying here.

That second outcome is publishable but changes the paper's subject.

## Would success merit an oral or Outstanding Paper nomination?

**Oral: plausible on success.** That requires multiple domains, a prospective lock, strong baselines, theory that explains why the audit target is cheap, and a simple released tool.

**Outstanding Paper: still short.** The following would be missing:
1. A general lesson that changes practice beyond MT QE, which needs the reward-model replication to be strong rather than exploratory. Your current +3.2 / +0.27 split is not strong.
2. Evidence that practitioners actually face entrant-shift decisions at the frequency implied. Usage data or a documented deployment scenario would help.
3. A sharp guarantee for the audit, such as finite-sample decision error at budget b as a function of disagreement mass, stated simply enough to be quoted.

Outstanding papers usually overturn a habit. Here the habit is "pick the judge with the highest agreement." You can only overturn it if you show a cheap replacement that wins.

## Where the old exact ranking results belong

- **Keep:** the College Math F64 non-identifiability result and the eleven-accuracy theorem. They are the theoretical spine of either paper.
- **Cut from the main text:** the GPQA opponent-pairing result (13! orders, preserving 13 judges' scores). It concerns a different object, opponent assignment, and is a score-aware worst case. Your own uniform-reassignment numbers show it is unrepresentative (1.41e-6 runner-up wins; IFEval effects of +.32 pp). In the main text it invites the "adversarial curiosity" critique and dilutes the decision focus. Give it one motivating sentence and an appendix, or a separate short note on pairwise-benchmark construction.

## Brief verdicts on the other options

| Option | Verdict |
|---|---|
| Theory-first | Not recommended. Precedent is close and the practical J shows no gain. |
| Stronger fixed-system controls | Mandatory, not optional. They decide which paper you are writing. |
| Entrant intervention without grades | Already failed; do not iterate. Add grades. |
| WMT26 | High value if prospective and permitted; never the sole validation. |

**Bottom line:** spend the next cycle on baselines first (ensembles, language-ID, hybrids; about two weeks), then on the disagreement-audit test across independent archives. Let those outcomes decide between the ambitious paper and the honest reporting paper.
