# The practice effect and the deployment effect point in different directions

December 17, 05:08 UTC. Development only. All 48 reruns in the [factorial study](307_factorial_pre.md) finished and passed independent reconstruction (analysis jobs 7800853 and 7801118). We use three repeated runs of four policies per model and domain, averaging within paired tasks. Each collector gets the same sequence of requests and up to eight proposals per request. Later successes and training examples can change when the agent changes. The unit is a new TaskBench request, with menu and requested tool count supplied. No APIs run.

P in position one means practicing decisions under residual pressure, using an anchored loss and a second exposure without episodic assistance. U means drawing a uniform eligible request and then a uniform comparison and training on a pairwise loss. P in position two means fitting the external program and store under a second exposure, L a single local exposure. First compare the complete agents, then remove both external parts at evaluation and keep the fixed planning solver. All numbers are percentages.

|Size, domain|UL|UP|PL|PP|UL model|UP model|PL model|PP model|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|[1B multimedia](../results/skills/graphs/factor307_1_m_repeat_summary.csv)|58.28|62.66|58.20|63.82|38.18|41.34|30.18|33.10|
|[1B Hugging Face](../results/skills/graphs/factor307_1_h_repeat_summary.csv)|42.71|47.35|42.24|47.16|28.46|31.74|20.82|20.68|
|[7B multimedia](../results/skills/graphs/factor307_7_m_repeat_summary.csv)|58.89|64.13|59.20|64.36|57.66|55.20|53.43|51.58|
|[7B Hugging Face](../results/skills/graphs/factor307_7_h_repeat_summary.csv)|45.90|50.87|45.48|49.23|40.41|37.69|35.77|34.74|

Paired differences in percentage points with 95% percentile intervals over tool-set clusters. These condition on the three training seeds. The underlying tables include equal-weight groups, sensitivity to omitting one cluster, seed ranges and a joint resampling check.

|Size, domain|PP−UL complete|PP−UP complete|UP−UL complete|UP−UL model|
|---|---:|---:|---:|---:|
|1B multimedia|+5.54 [3.15,8.11]|+1.15 [−.08,2.53]|+4.39 [2.05,6.93]|+3.16 [1.17,5.18]|
|1B Hugging Face|+4.45 [1.73,7.13]|−.19 [−1.39,.98]|+4.64 [2.10,7.19]|+3.28 [1.55,5.06]|
|7B multimedia|+5.47 [3.06,8.03]|+.23 [−.85,1.33]|+5.23 [2.89,7.74]|−2.46 [−4.27,−.64]|
|7B Hugging Face|+3.33 [.96,5.63]|−1.64 [−3.07,−.25]|+4.97 [2.56,7.38]|−2.72 [−4.27,−1.20]|

* The complete agent improves across all four settings. Changing the external training objective explains most of that difference. The additional model practice recipe hurts the 7B Hugging Face agent relative to ordinary practice under the same deployment. At 1B Hugging Face the PP model is 11.06 points below UP while their complete agents are within 0.2 points.
* The store also matters, particularly in Hugging Face. Removing the keyed read from UP costs 9.00 and 8.91 points there, or 3.00 and 5.39 on multimedia. The same changes have different effects when the remaining components are refitted. Simply disabling a component measures dependence, not the gain from training with it.
* UP versus UL changes how a task is approached. Uniform practice still draws from the acquired archive. The model subsequently tested alone has no access to the changed rules. The sign of this contrast switches across sizes. The [recipient test](317_archive_pre.md) and [crossed sizes](317_transfer_pre.md) check how much can be reproduced by the experiences themselves. These exploratory observations cannot establish a general model size effect.

Scope. This comparison does not establish superiority to sequential training or arbitrary agent learners. It is the wrong contrast for claiming that the gradient used for practice improved transfer. A deployment rule that gives a trained model extra help should also be offered to the simpler baseline.
