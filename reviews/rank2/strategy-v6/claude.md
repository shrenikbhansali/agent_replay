# One opportunity: show what the judge needs to see

## Recommendation in brief

**The contribution.** Pick one causal claim: *judge-based selection over model pools mostly selects authors rather than answers, and what the judge is shown determines whether it discriminates answers.*

Your evidence intervention (Q/E/W) already varies the external information the judge receives. The missing arm varies the information the judge receives about the author. Both arms feed the same decomposition into a generator-mix term and an association term.

**The next high-risk experiment.** Run the three planned 14–32B judges on the five tasks under two renderings:

- **Full response**, as now.
- **Answer-only**: the canonical parsed final answer with no trace and no style. Score each distinct answer class once and break ties by historical priority.

Seal the analysis before any of these judge outputs exist.

## Reframe with your own headroom figures

- **Expansion has a small ceiling.** Availability rises only from 88.07 to 92.60, so admitting sixteen systems can gain at most about 4.5 points.
- **Selection within the four has a large gap.** The gap is 88.07 − 73.61 = 14.5 points.
- **The judge already loses before expansion.** At four systems it scores 73.61, below the historical leader alone at 76.19.

So the main finding is not that expansion hurts. It is that judges cannot beat "deploy the historical leader" even within a curated menu. D should be the last test in the sequence, not the first.

## Why this test and not another

Your decomposition shows that preferring better generators recovers 10.32 points, while item association recovers only 2.73. The decomposition cannot tell apart two explanations:

- **Recognition**: the judge rewards strong authors' style.
- **Reasoning**: strong authors' traces genuinely carry correctness evidence.

Only an intervention on what the judge sees separates them. The answer-only rendering is also:

- **Within your stated scope**, since it changes the information the judge receives.
- **Cheaper**, because it needs fewer calls than full rendering.
- **Clean on grades**, because the archived grades stay fixed.

## Run this first (about one CPU-hour, no grades needed)

On the existing reward-model scores, take within-question pairs of different generators whose parsed final answers are identical. Restrict to pairs where both answers parse.

Within such a pair the grades are equal by construction, provided the grader is a function of the parsed answer. Verify that assumption. Under it, any systematic score gap is grade-irrelevant.

Estimate a within-class author AUC: P(the historically stronger author scores higher), using linked-question resampling. This statistic never reads grades, so it is honest even on archives you have already inspected.

**Kill switch 1.** If the pooled upper confidence bound is at or below 0.55, recognition is not the mechanism. Drop the rendering experiment and make SQuAD the lead (see below).

## The sealed primary test

Use a fixed sequence, equal task weights, and linked-question paired intervals. The adjusted rule is historical generator mean plus a nonnegative slope fitted on the history fold only.

| Step | Hypothesis |
|---|---|
| H1 | At the historical top four: adjusted answer-only minus adjusted full > 0 |
| H2 | Adjusted answer-only at width 4 beats all of: (a) the single historical leader; (b) priority-tied majority vote over available answers; (c) judge-as-generator added to the vote, with its generation charged |
| H3 | The association component at width 20 rises under answer-only |
| H4 | Adjusted answer-only D (from 4 to 20) ≥ 0 |

Control (c) is essential. Answer-only judging may simply be the judge re-solving the problem.

**Primary specification.** Make the instruction judges primary. Report the reward models as secondary: they were trained on full responses, so answer-only is off-distribution for them.

**Compute.** Judging is mostly prefill with one-token verdicts. The judge-as-generator control is the main expense, so cap it at one generation per question per judge.

## Decision rule for abandoning this recommendation

Abandon the author-versus-answer headline if any of these hold:

- Kill switch 1 fires.
- The lower bound for H1 or H2 is ≤ 0 on the pooled data.
- H2's point gain over the leader is below 1 point.
- The effect is positive on fewer than 4 of the 5 tasks.
- The effect is positive for only one judge.
- The effect fails on the fresh sealed replication task.

Your fallback is the confirmed negative paper. It would report:

- Curated selection beats judging.
- The exact headroom accounting above.
- The decomposition.
- Evidence as the only lever that moves association, with lexical controls matching it so far.

That paper is solid on its own.

## Would full success reach the award bar?

Probably not by itself. I would put it at roughly 10–15% even given complete success, and that is a judgment, not an estimate.

The decomposition is an elementary covariance identity. Several literatures are adjacent, and I cannot verify how close any of them comes, so check before claiming novelty:

- Self-preference bias in judges.
- Verbosity and style bias.
- Best-of-n overoptimization.
- Verifier-weighted majority voting.
- Pairwise ensemble rankers.

Full success becomes award-competitive only if all of the following hold:

- Answer-only judging beats the leader by several points.
- The result replicates on a fresh sealed task.
- The within-class author AUC becomes a reusable diagnostic.
- An analogue transfers to at least one archive outside LLMRouterBench.

## What would change my answer

- **SQuAD comes in strong.** If E beats both the occurrence-preserving permutation and a question-overlap sliding-window baseline (add that baseline now), and D_E > 0, then semantic use of evidence becomes the headline. The rendering test becomes secondary.
- **Scale alone fixes selection.** If the full-response 14–32B judges already beat the leader clearly, the lever is the judge itself, not the input design.
- **Prior work already did this.** If a paper already shows that author-blinded judging beats full-trace judging for selection over model pools, novelty collapses.

## The strongest counterexample

On KOR-Bench, FinQA and Knights and Knaves, the trace may be the evidence. On the hard items where the top four disagree, an answer-only judge must re-solve the problem. A 14–32B judge may be weaker than those generators exactly there.

In that case answer-only reduces to the judge's own accuracy and is dominated by control (c). Even the within-class author preference could be a valid proxy for correctness, and stripping it loses information whenever the explicit prior is misspecified for an item. The slope of zero on Knights and Knaves shows that some tasks may offer nothing to recover at all.

## Keeping the test honest on inspected archives

- **Stage 0** is grade-free, so it is clean as it stands.
- **Freeze before generation.** Before any new judge output exists, fix and hash:
  - prompts;
  - the canonicalizer, unit-tested only on parse behaviour with no grade access;
  - the rendering for unparsable answers;
  - the prior-regression specification;
  - all estimands and thresholds.
- **History first.** Score the history fold, fit, then seal the assessment predictions before scoring assessment.
- **Residual leak.** Your choice of hypothesis was informed by grades you have seen. Unseen judge outputs protect against tuning on outcomes, but not against that selection. Confirm on a task whose grades nobody has opened, held by a collaborator or hashed. I cannot tell which LLMRouterBench tasks remain untouched. If none do, state this limitation explicitly.
- **Report every prespecified conjunction**, including the failures.

## Cut from the main paper

- **The pair-balanced game.** It is worth 0.009 points and transfers at −0.69. Move it to the appendix or a separate theory note.
- **The spanning-forest equivalence.** Same treatment.
- **The top-4 versus random-4 reversal.** Reduce it to one cautionary paragraph, since it is easy to construct.
