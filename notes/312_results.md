# Replaying the learned system after its weights change

05:15 UTC. Fixed-feedback experiment [312](312_substitution_pre.md). These are development estimates on TaskBench. They do not establish an effect on externally executed tasks. See also [the online experiment](307_results.md), in which changing the deployment changes which examples the learner acquires.

### Reproduction and correction

The first version of the repeated-seed analysis classified an arm by testing equality to L. This failed for L307 and all other suffixed single-exposure arms in the counterfactual baseline and in the fixed-scale sensitivity analysis. The saved deployment and grading of the original live learners in 299, 305 and 307 are unaffected. The replacement reads the actual issued objective from the archived arguments and checks it against an independent arm mapping. A second discrepancy was numerical. Diagnostic 7801777 ran a fit with 1,500 iterations allowed where the actual agent used 900. A score difference of .000222 changed one candidate plan. The other 7801778–81 checks serve only as diagnostics.

Use **only** [refit_exact.py](../src/refit_exact.py) with the original budget, NumPy dispatch and convergence tests. Never merge earlier files with prefixes refit312 or checked312. Jobs 7801802–05 reconstructed the final fitted strategy using only the recorded feedback and measured logits for all 60 runs across the pilots and replications. Each of the 60 reconstructions matched issued rule scores, episode coefficients and agent scores on every evaluated action with reported maximum absolute difference zero. No first plan changed. We require equality of deployed predictions in addition to checking convergence and a numerical bound. Tables prefixed exact312 and ans312 come from this version. The [aggregator](../src/report_refit.py) uses 8,000 paired bootstrap resamples of whole tool-set clusters (7801936–39). It reports the mean across the three training seeds per prompt, keeping seed 299 separate as discovery.

### Results for ordinary uniform practice and two-exposure deployment (UP)

We hold the final verified archive fixed. Fit the same external objective with initial model scores, then switch in the final model, then switch the rules and the episodic records to their final versions. This isolates where a change is expressed given that archive. It is a retrospective intervention, since the earlier learner lacked many of these successful episodes. Score gaps compare a reference choice with a single legal exchange, conditional on the reference tool set for tree edges. We count gaps with neural increase above .01 but deployed change below −.01. We separately check exact plans under the path and typed tree solver.

| Model and source | Reverse among increased gaps, % (95% interval) | Fixed-scale % | Rule offset | Memory offset | Combined offset |
|---|---:|---:|---:|---:|---:|
|[1B multimedia](../results/skills/graphs/ans312_1_m_r_conditional.csv)|24.87 [23.26,26.50]|11.32|.559|−.111|.448|
|[1B Hugging Face](../results/skills/graphs/ans312_1_h_r_conditional.csv)|20.69 [19.54,21.90]|12.09|.535|−.203|.332|
|[7B multimedia](../results/skills/graphs/ans312_7_m_r_conditional.csv)|17.05 [15.58,18.60]|12.01|.457|−.046|.411|
|[7B Hugging Face](../results/skills/graphs/ans312_7_h_r_conditional.csv)|19.33 [18.28,20.42]|15.78|.480|−.177|.303|

Here an offset is minus the inner product of the change in that external component with the change in the bounded model score divided by the squared norm of the latter. The rules counteract the model in aggregate. The local records act in the opposite direction. Neither sign is guaranteed. Rates in this table weight individual exchanges equally. The files include equal-request sensitivity, alternative score thresholds, and the original scale held fixed. In the primary experiment recalibration is part of the model update.

| Model and source | Raw model improvement | Model change with old external state | Further change from rewriting both | Overall |
|---|---:|---:|---:|---:|
|[1B multimedia](../results/skills/graphs/ans312_1_m_r_cases.csv)|18.48|1.39|+.38|1.77|
|[1B Hugging Face](../results/skills/graphs/ans312_1_h_r_cases.csv)|23.72|2.63|−.05|2.58|
|[7B multimedia](../results/skills/graphs/ans312_7_m_r_cases.csv)|15.24|.54|+.08|.62|
|[7B Hugging Face](../results/skills/graphs/ans312_7_h_r_cases.csv)|12.24|3.47|+.23|3.70|

These are percentage point changes in exact joint plans, with the fixed menu and requested action count. The first column compares raw logit differences under the fixed solver. The other columns use bounded scores in the agent. A change in one improving score can be very far from a decision boundary. Counting such score reversals as incorrect final actions would vastly overstate the evidence. The much larger observed differences in 307 concern **different external objectives and feedback histories**. These checks support studying response and substitution, with little evidence of a large mean exact-plan loss due to rewriting under the same objective.
