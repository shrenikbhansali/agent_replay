# Can a checkpoint give itself a second opinion?

## Recommendation

Use the already generated direct solutions as a second channel beside the verifier's verdicts. Ask **whether a system should release an answer on agreement when its solver and checker share a checkpoint**. Reassign those two jobs while preserving both roles' complete output distributions on every question. The first experiment below tests a deployment decision under a fixed service quota. The second serves everyone, with a fixed fallback when the two disagree. Both have a clean null. A substantial deployment advantage can disappear even if wrong answers recur much more often under checkpoint reuse.

This addresses the practical objections in the [v2 reviews](../reviews/rank2/draft-v2/claude.md) and [both](../reviews/rank2/draft-v3/claude.md) [v3 reviews](../reviews/rank2/draft-v3/codex.md). The historical five-task reversal, +6.37 points from random four and −8.98 from historical four, can arise from fixed generator preferences. On NQ the passage interaction was 13.57 points, yet first lexical match was competitive. Here each model can retain its exact generator preferences, average skill, support relationships, response style and question-specific successes under both assignments. A pure historical winner or the same lexical rule for every checker gives **zero assignment effect**. Meaningful stakes require outperforming competitive ways to triage or combine the answers.

This is a proposal independent of the [registered HotpotQA tests](../prereg/rank2_hotpot_trial.md). Freeze the specification, code, decision hashes and an explicit outcome-access record before testing. Do not silently amend that sequence or reinterpret an already examined archive as prospective. I read protocols, source, and older reviews only. I have not seen HotpotQA or SQuAD outcomes.

## Intervention

Fix HotpotQA, all eight O responses, retrieved R evidence for both roles, the registered three judges, official EM, and the existing historical priority. This is the operational case in which retrieval has already happened. Let $D_j$ be checkpoint $j$'s direct R solution. Let $V_k$ be the original **candidate** selected by checkpoint $k$'s R verdicts on O8. The checker never receives the direct solution as an additional input. It may naturally occur among the eight. This is agreement between a free solution and a constrained selection. No one is judging an answer explicitly labeled their own.

Compare the uniform three diagonal cells $j=k$ with the uniform six off-diagonal cells $j\ne k$ of the solver-by-checker grid. Integrate both exactly on every question. Both use one solution, eight existing candidate generations, and one set of eight verdicts. Every solver, checker and their marginal costs have the same frequency. Co-residency, caching, throughput and latency may differ. Distinct checkpoints can share data, training lineage and evidence. Never call the off-diagonal judgments statistically independent.

Use full trimmed responses, the official answer normalizer and **nonempty** normalized equality $A_{ijk}=1[D_{ij}=V_{ik}]$. Never accept two blanks or two strings normalized to empty. Release the checker's actual candidate on agreement. This keeps the original slate and archived grade valid even when direct answers lack reference grades. Compare literal stripped equality and the official metric's F1 as sensitivities. Use the registered Mistral correction sensitivity. Keep all rows, including truncations. Separate yes/no answers, fallback-only blanks, and bridge/comparison questions descriptively.

## 1. The second opinion at matched coverage

**Primary deployment target.** Serve exactly $\alpha=1/4$ in expectation in every ordered role cell. Write $m_{jk}=\overline A_{jk}$ over all assessment questions. On agreement retain with probability $\alpha/m_{jk}$, otherwise abstain. This batch rule uses unlabeled coverage only and is integrated exactly. If any of the nine cells has $m_{jk}<\alpha$, declare the fixed-quota policy infeasible, show all observed coverages and report natural agreement results. Do not lower the target after inspection. Equalizing within each role cell prevents a weak checker from disappearing from served requests solely because it agrees rarely.

Let $p_{jk}=\overline{A_{jk}Y_{V_k}}/m_{jk}$. With weights $w_{jk}=1/6$ off diagonal and $-1/3$ on diagonal, estimate

$$
G=\alpha\sum_{jk} w_{jk}p_{jk}.
$$

Positive $G$ is **fewer wrong releases per submitted question** under distinct checkpoints at identical coverage. $G/\alpha$ is the precision difference on served requests. Report all nine cells, both natural coverages and unconditional correct and wrong releases. Also show both cyclic derangements separately. Averaging prevents selecting a favorable rival. In the no-thinning rule a change of coverage alone can explain a change in errors.

**Mechanism test.** Measure whether a checkpoint replicates a *specific* wrong answer after conditioning on exactly who failed on each question. Let $W_i$ be the set of checkers whose selected answers failed. Compute

$$
L_i=\tfrac13\sum_{j\in W_i}\left[A_{ijj}-
  |W_i|^{-1}\sum_{k\in W_i} A_{ijk}\right],
$$

with zero for an empty set. This is the excess wrong agreement over reassigning wrong checker outputs uniformly among wrong checker positions on each item. It keeps every solver answer, every checker correctness indicator, the multiset of wrong answers and each item's difficulty fixed. The two assignments even agree on **both-correct and both-wrong counts**. Count the fraction of all items that have at least two distinct wrong checker classes and at least one matching direct response. Such items support the signal. A repeated yes/no error shared by every failed checker contributes nothing. This is an exact diagnostic with hindsight, with no random-exchangeability p-value.

Repeat the reassignment within each wrong-answer stratum defined by literal passage occurrence and singleton versus repeated candidate class. Remove the generator families represented by the checkpoints in a separate raw rerank sensitivity (all OLMo and Qwen generators together). Report the lost opportunity count. Effects can reflect retrieval shortcuts, templates, memorized errors or family-specific output conventions. The claim concerns shared *recorded* errors. It cannot establish model reasoning, intentional preference or factual falsity of an unmatched alias.

**Strong alternatives at the same quota.** Uniform thinning is the simple policy under test. An affirmative practical claim also needs hard competitors.

1. Keep the same $V_k$ and use no direct solution. Train a ridge-logistic probability that $V_k$ passes. Use checker indicators, raw top logit, margin against the best different answer class plus an indicator if absent, winning historical position, candidate vote share, support, occurrence count, response length and blank flag. Add support × votes and margin × votes. Fit one model on the historical bank only, each question with total weight one, fixed ridge 4 and the existing NQ scaling. Rank the unlabeled assessment batch by predicted probability in each role cell, serve the highest quarter and fractionally resolve boundary ties.
2. Add solver indicators, agreement, solver support, vote share, length, blank flag and interactions of agreement with checker margin and votes. Fit this same model family separately for each assignment using *all* historical rows under its role weights. Compare same versus distinct at the same quarter using the same quota rule. If calibration eliminates the gap, the conclusion concerns raw agreement alone. Show an additional agreement-restricted variant prioritized by confidence among eligible matches.
3. Also serve the history-trained cheap O8 selector with confidence from its selected answer, and $D_j$ on agreement with another direct $D_k$ ($k\ne j$) at the matched quota where feasible. The latter requires only two direct calls and no slate. Compare direct agreement to $D_j$ matched with the cheap O8 selector. Include both full costs and the case of an existing slate. A winner over same-checkpoint verification can still be dominated by these alternatives.

Freeze every feature and penalty before reading history outcomes. For fitted meta-features, construct predictions and historical priority from linked fivefold training sides before fitting on held-out historical features. Refit once on all history. Never use passage correctness, retrieval hits, reference-derived answer types or assessment outcomes as policy inputs. Only the primary ratio comparison needs a confirmatory test. Rank-based confidence controls are separate batch policies with uncertainty recomputed at the quota including ties.

## 2. When every question must be served

Take $B_i$ to be the existing history-trained cheap O8 selector with true retrieval access, without verdicts or direct solutions. On nonempty agreement return $V_k$, on disagreement return $B_i$. This is also a majority of three recommendations with the cheap policy breaking a three-way split, except for the empty-answer safeguard. It never gives a model an extra candidate. All three proposals are evaluated on all questions for the controlled cost comparison.

The assignment contrast is

$$
G_{\rm all}=\overline{\sum_{jk}w_{jk}A_{ijk}(Y_{V_{ik}}-Y_{B_i})}.
$$

Separate positive repairs of $B$ from damage to it under each law. Many apparent confirmations are irrelevant because $B$ would release that same class. Report the fraction of questions whose available action actually changes and the policy's level relative to $B$, raw $V$, calibrated full selection, standalone $D$, and two direct answers with history-priority tie breaking. A stronger disagreement rule trains one history-only ridge-logistic model on the rows where $B$ and $V_k$ have different grades to choose between them, using the same cheap, solver and checker features as above plus $B$ support and vote count. Use total pre-filter weight one per question and prefer $B$ for ties or absent training disagreements. Fit by assignment. If the rule cannot improve upon a strong direct solve or cheap baseline, restrict any recommendation to selective release.

On single-reference HotpotQA the two-answer oracle $Y_D\lor Y_V$ has a useful identity. Its distinct-minus-same difference equals **same minus distinct both-correct mass**, since both marginal grades are fixed. If successes are represented by a single nonempty normalized class, the latter is also the excess correct agreement. Thus a larger two-answer oracle and more same-model correct confirmations are compatible. This oracle is diagnostic only, since the fallback policy may neither release an absent direct answer nor use labels. With multiple references, correct answers can differ after normalization. Count both-correct events directly.

## Feasibility, precision and stopping

The [panel source](hotpot_panel.py) has `direct[n,3,3]`, `answers[n,8,2]` and `scores[(arm,tag)]`. [Decision code](hotpot_decision.py) already produces `solve_r` and `or8` indices into one aligned bank, plus normalized classes. Recheck nonemptiness from strings. All nine pairings require 44,181 combinations on 4,909 assessment questions, with only one statistical observation per question. No further HotpotQA generation, rating or model loading is needed. Never count the nine cells as independent.

Before outcome access, aggregate signed policy masses by normalized candidate class on each item. For $G$, the coefficient of class $c$ is $\alpha\sum w_{jk}A_{ijk}1[V_{ik}=c]/m_{jk}$. For $G_{\rm all}$ use the signed difference of the actual release class masses. The itemwise extremes over these coefficients and zero give exact arbitrary-reference EM bounds in HotpotQA. Pool signs before extrema. If a practical improvement is excluded by this ceiling, publish that limit. A gap in raw agreement need not confer any advantage after these cancellations.

For $G$ use the centered influence vector $\phi_i=\alpha\sum w_{jk} A_{ijk}(Y_{V_{ik}}-p_{jk})/m_{jk}$. Apply the existing component-sum variance formula and paired linked bootstrap, recomputing denominators. Report infeasible draws and do not quietly discard them. For a claim about the quota require feasibility with slack in each cell, using simultaneous lower bounds on all nine $m_{jk}$ or predeclared conservative margins. The ratio itself remains a descriptive comparison when service is infeasible. For $L$ and $G_{\rm all}$ use paired item differences directly. Use one-sided .025 for the fixed positive $G$ direction with a two-sided interval. Test $L>0$ only after $G$ if making a mechanism claim. Keep all further contrasts secondary, including the nonselective test.

With 4,909 assessment items the approximate 80%-power minimum detectable difference is **4.0 times the effective per-item standard deviation in percentage points**, where effective SD is cluster SE times $\sqrt{4909}$ on the unit scale. Hypothetical SDs 0.125, 0.25 and 0.40 therefore imply 0.50, 1.00 and 1.60 points. At quarter coverage a one-point gain per submitted item requires a four-point precision gain. Estimate SD from linked, held-out historical folds before assessment. Use one point per submitted item as a substantive target. An imprecise result cannot establish equal quality. My main concern is a small ceiling for the nonselective rule because correct votes may already match the fallback. A large raw agreement change with no precision benefit would be a useful negative finding.

**Replication budget.** If the grade-free screen and historical precision warrant it, prioritize direct E solves on the [SQuAD full-containment bank](../prereg/rank2_span_design.md), where candidate support cannot explain within-menu preferences. Keep all ten existing reader outputs, unchanged grade identities and article-level inference. Only E is needed for the main pairing. Q is a diagnostic for shared context. I would skip B initially. Full-containment does not force direct answers to be extractive. Several references can pass, so the single-reference upper bound needs replacement by a class-consistent TV bound. The limited number of article clusters is a power constraint.

On [NQ](../prereg/rank2_helm_design.md) direct E calls could test corroboration while releasing only the archived winner and grading it by its own recorded outcome. The approach needs no new grading of free solutions. Use the original weighting, acknowledge possible disagreement between archive grades for equivalent strings and retain development status. Q and B are optional. Neither replication should require adding direct answers to a candidate set or changing a locked primary analysis.

**Decision.** I would implement the HotpotQA core first. Its strongest possible result is fewer incorrect releases at fixed throughput by changing only which checkpoint corroborates an answer, with equal solver and verifier skill and equal expected logical work. If only the wrong-answer diagnostic survives, report that dependency with the measured operational ceiling. If calibrated or direct-only triage dominates, avoid a deployment prescription.
