# How many terminal checks are necessary to measure every interaction?

17 December, 05:50 UTC. [Question and controls](324_edits_pre.md) · [Theorem and equality cases](324_rectangle.md) · [Implementation](../src/interaction.py) · [Independent action and reward checks](../src/editreport.py).

The label-free answer table is the first result. In a given request the model change may alter the action only if the rule change is present. Seeing this pattern identifies where rewards are necessary. A separate observation of the rewards tells us whether this interaction matters for success. Consider a complete factorial crossed over two choices each of weights, program and episodic assistance. We ask for **every interaction of order two and three**. This is a question about diagnosis. The same outcome budget does not reconstruct main effects or rank all eight policies.

### TaskBench

Use 312 UP, uniform practice with the two-exposure deployment, changing one component at a time between the initial and final weights and their corresponding rewrites. The final approved archive is fixed. The same 433 or 711 development requests appear with each of three training seeds. Average within request. Publicly infeasible graphs are a single known-failure outcome. A checker only returns one bit per feasible plan and at most one plan can succeed. Algorithms check the complete latest plan first when eligible, then the first plan, then the two joint swaps and the four remaining hybrids. They deduplicate and stop upon success. For the interaction-only algorithm a check is eligible only if the outcome has a nonzero coefficient. No feedback is needed means that every interaction is determined by the action table. Nonzero reward interaction is the observed prevalence of at least one such effect. Additional cost assumes a terminal check of the complete new agent already occurred if feasible.

|Model and source|All outcomes, checks per task|Interactions only|No feedback needed %|Nonzero reward interaction %|All, additional|Interactions, additional|
|---|---:|---:|---:|---:|---:|---:|
|[1B multimedia](../results/skills/graphs/edit324_1_m_tests.csv)|1.074|.169|90.45|3.54|.100|.081|
|[1B Hugging Face](../results/skills/graphs/edit324_1_h_tests.csv)|1.273|.463|75.81|8.44|.277|.229|
|[7B multimedia](../results/skills/graphs/edit324_7_m_tests.csv)|1.060|.099|94.61|1.62|.082|.048|
|[7B Hugging Face](../results/skills/graphs/edit324_7_h_tests.csv)|1.244|.401|79.47|6.89|.247|.207|

All eight agents are often identical on a task. Comparing to eight fresh verifications would exaggerate the saving. With the served outcome in hand there are only .08 to .28 other checks left even for complete measurement. The extra saving from calculating just interactions is .02 to .05 checks per request. Offline tables use 10,000 paired bootstrap resamples of tool sets, conditional on the observed seeds. Plans use known tool counts and include distractors. These are predictions, without real tool execution.

### WebShop

Use 321 with the binary reader, 192 updates, and the same four configurations per goal. The lexical ordering of products is always applied. Origin means a zero vote for all three components, breaking ties by that lexical ordering. It gets 41.74%, distinct from the 49.41% all-field heuristic. At the other endpoint the model vote is its predicted probability, the program comprises the corresponding learned feature coefficients, and memory contributes its separate signed read. Unlike a unique reference plan, several commitments can succeed in a menu. We make no assumption that one reward identifies the others. Model size is a crossed comparison of two independently trained systems.

|Versions|All outcomes|Interactions only|No feedback needed %|Nonzero reward interaction %|All, additional|Interactions, additional|
|---|---:|---:|---:|---:|---:|---:|
|[Origin to 1B](../results/skills/shop/edit324_origin_to_1x192_tests.csv)|2.584|2.296|10.18|32.01|1.584|1.538|
|[Origin to 7B](../results/skills/shop/edit324_origin_to_7x192_tests.csv)|2.565|2.292|7.67|32.01|1.565|1.524|
|[1B to 7B](../results/skills/shop/edit324_1x192_to_7x192_tests.csv)|1.599|.817|61.95|7.23|.599|.463|

A new implementation of all three components requires almost every distinct commitment to assess. Between two already trained systems, .817 new rewards suffice, or .463 beyond the served reward. All costs refer to exact recovery of the contrasts under these response assumptions after computing the policy table. They exclude the cost of generating the answers and inspecting products. The offline measurement used previously graded rewards, including the four diagnostic commitments, and pays no new training reward.

### Probability check

For each request, draw model versions and external choices independently with replacement. The latter are the four combinations of program and memory. Compute p and q, probabilities of a different action after replacing just one side. The [lower bound](324_rectangle.md) on the probability r of a nonzero mixed coefficient is p q. Average each quantity over the observed requests and seeds, including the product before averaging. For 7B Hugging Face, E[pq]=.0151 and E[r]=.0452. For 1B versus 7B WebShop, .0255 and .0854. For origin to 7B, .0794 and .2255. None is a claim that these requests attain the worst case. These action-only quantities include the publicly known invalid outcome as an action.

### Checks and correction

CPU 7802763 passed all 4,140 partitions of the eight cells, all 21,147 equality patterns on three by three tables and 11,280 weighted cases. The cube check used independently calculated ranks and supports. [Test record](../results/skills/check324.json). Extraction 7802718/19 first failed to serialize infeasible plans. The corrected 7802742/44 recovered every hybrid from 312 and checked every graded bit across 12 systems before this analysis. WebShop 7802839 validated the 321 arms. The first TaskBench cost run 7802838 stopped on an incorrect assertion that checking only essential actions must always be cheaper. Suppose an irrelevant outcome has zero coefficients and happens to be the one true plan. Its approval can save several checks. This occurred for all interactions on 2, 6, 0 and 1 seed-request pairs respectively in the four rows. The [archived version](../revisions/324/editreport_first.py) produced the WebShop tables. The updated assertion verifies the exact condition for a reversal. It changes no estimates. Corrected job 7802857 completed all four planning rows and reconstructed every interaction using only the eligible checked outcomes.

