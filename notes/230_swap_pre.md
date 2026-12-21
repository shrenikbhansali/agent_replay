# 230 | Which comparisons would the agent also have observed if it were wrong?

Prospective at 19:26 UTC on 16 December. Motivated by #228. The top-five success of goal-blind popularity made raw task success alone inadequate to claim learning a transferable preference. #229 training is underway. This protocol is exploratory and applies only to the 512-game development subset first.

## Mechanism

A harness decides how to query a tool, which results to keep and when to stop. The data that later teach the model depend on those same choices. For example, observing both a failed search at desk A and success at shelf B does not by itself give an unbiased comparison. If the actual target had been at A only, the harness would have stopped before B. Practical, seemingly natural feedback is selected by the policy itself.

Consider two inspections a,b and two candidate subgoals g,h. Require exactly opposite answers on these inspections. One action succeeds uniquely for one goal, the other action uniquely for the other. Replace those four outcomes by their alternative assignment. Would the same harness have reached both inspection results? Preserve its starting weights, memory state and random choices when checking. With a fixed ranking and first-hit stopping the answer is no for every such square containing the issued query and yes for the others. For adaptive execution, replay from the recorded prefix and require both versions to authorize the same observation prefix through this pair. Stop if the counterfactual takes an unlogged action. Never invent an unseen result.

The pair of goals makes global location popularity insufficient. A model can score both correctly only by changing its preference with the goal. Hold the room, positions, costs and available actions fixed for the matched decision. Permit arbitrary model scores but train using their cross-difference. Do not interpret a positive cross-difference as both actions being correct without checking both. Include random tie-breaking fixed across goals.

## Initial tests

Use the same actual visits, rooms, source and sealed logs as 229. Train 40 steps of 8 squares (32 independent text windows) per update. Draw the two actions and two goals without using any unobserved outcomes. Compare
1. a conditional logit loss on the cross-difference of two preferences, requiring that the pair be observable under either orientation,
2. the same loss with no replay criterion,
3. independent pairwise losses on exactly the same four prompts as case 1,
4. a control with goal labels permuted consistently across the square, retaining the same number of contrasts.

Use the same prompt variant for a square, rank 8 full LoRA, 3e-5. Keep the 40-step endpoint. Compare against 229, the raw model, and counts with and without a model prior. Charge every simulator interaction, gradient step and text input. Include an independent choice likelihood learned from *each* observed Bernoulli outcome if scaling, since stopping alone does not automatically bias that estimator.

Primary mechanistic outcome is the mean fraction of two correct decisions on the same room and *the same two possible locations*, averaged per room. These derived probes are constructed by the evaluator at scoring time from the 227 environment and never fed back to the policy. Report both-all-correct, sign of logit cross-difference and separate generalization to goals never issued during training. Compare a second, goal-blind rank calibrated on aggregate location exposure, location-adjusted scores and availability stored in memory. Also evaluate a full-room search without showing the two known-good candidates to the agent. The paired upper limit of 50% for a goal-independent ordering holds only on the two-location probe.

If these gains are small, treat the theory as the result and investigate whether a different ecology makes the comparison consequential. Use an explicit controlled null where every location has the same value for every goal except fixed site popularity, varying the behavior policy and online censorship. No claim that a conditional interaction law is exact for real household placements. Repeat on multiple splits before drawing general conclusions.

## Claim boundary

The starting point is conditional estimation with fixed margins, including tetrad logit (Graham, Econometrica 2017), adaptive inference and first-click feedback. Hindsight relabeling and paired training examples are standard. The extra work is to use the controller itself to identify counterfactual selection, design its next code revision for the type of evidence that survives, and test real parameter improvement on later tasks. This requires executing a learning loop. Static contrastive supervision is a diagnostic.
