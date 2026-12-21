# When should a program transformation overrule the existing agent?

December 17, 11:54 UTC. [Source library](395_edits_pre.md) · [Initial selectors](396_select_pre.md). The initial selectors submit none of the new successes at either scale or training context, although four edited variants extend coverage by 28–67 questions. We have seen those aggregate results and the first 384 runs. We have not measured the following intervention. A new development study on the same splits.

### Idea

For a question already answered correctly, the successful program serves as a local test of the agent's other programs. For an executable new program, a different multiset of rows certifies an error, and identical ordered rows certify a pass. For the test to be useful to a new operator, the controller should judge the *content* of competing answers and lack access to the operator identity or whether the answer was presented as the original. Otherwise synthetic variants of a known positive teach the trivial shortcut of always accepting the original. These particular learners never see the original grade of a new question or the reference SQL.

### Design

Train a pairwise quality function from an approved answer versus examples that can be certified wrong. The score can depend on the public question, execution, result shape, SQL clauses and whether the selected fields and operations fit the question. It never sees prompt, slot, generation order, query ID, database ID, rule ID, training label standing in as a feature or the other scores. The learner receives a difference of two feature vectors, the negative of that difference would favor the other answer, and there is no intercept in this comparison. The model can still learn unintended regularities. In particular an accepted program may be stylistically distinctive.

Four sources of comparison data are available.

1. The prefix collector's own approved programs and the actual failed alternatives. This also measures the value of just changing the controller features.
2. Transform the approved programs in the same prefix with the new library. Retain the original and the newly certified errors. This uses additional local database calls but no language model generation. Do not induce support on the same database as the edited question.
3. Use the final 1,436 calibration questions with approvals from the old controller. Observe the corresponding programs from the new solver. The original and fresh executions are already paid for in 396. Infer contrasts only using observable agreements and rejections.
4. Combine all sources. Give a question total weight one in each source in which it occurs. Report which extra information and execution budget each learner uses.

Use the same three drafts and top four edits as 396. Preserve the learned base action unless an edited **new result** scores above all three original responses by at least log(5) under the shared scoring function. This is an uncalibrated margin. The joint fit is primary at 7B D. Report the other sources, 1B and M-training sensitivity, and margins 0 and 3 as diagnostics. Contrast against the original three calls, the identity-aware refit and four full calls. Count solved and damaged submissions and all additional costs. The earlier observation that D M G X is an imperfect fourth call motivates stronger sampling controls, especially before claiming a compute frontier. All comparisons condition on archived draws. Any positive development result needs replication.
