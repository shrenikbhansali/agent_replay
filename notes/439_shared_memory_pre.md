# Should three calls of an agent read the same memory?

December 17 at 15:22 UTC. [Prompt study](414_results.md) · [Paired assignments of learner versions](438_marginal_pre.md). The 414 treatments used different distributions for individual calls. This distinction matters for the causal question. Here we change only the relation between the calls. No new sampling call for this experiment has been made.

### Intervention

Use the same public input, archive, solver, demonstrations, and trained revisions D and M from 414. For each request form three disjoint triples of demonstrations by retrieval (M,J,K) or random selection (X,U,V). With each triple run the same three calls, a greedy call then two temperature 0.7 draws under full vocabulary sampling. The result is a three-by-three array with the triple indexing rows and the decoding rule indexing columns. Greedy cells and the first row already exist. Use a separate seed range for each new cell. Fix all nine outputs before grouping them.

* Shared memory picks one row uniformly and takes that row's three calls.
* Different memories chooses one row per column without replacement. Average over the six possible permutations, including both cyclic directions.

Both procedures spend three calls on any one request. In the finite evaluation each first, second and third call is drawn from **exactly the same distribution** with both procedures. No other call can change its prompt, response, correctness, validity or token length. Any change in coverage is due solely to how these answers are grouped, which can alter the number of redundant successes even if the average number of correct answers is identical. Example choices on a particular request never depend on a grade.

Use the existing set likelihood to learn a selector per panel from public information and the same 1,436 earlier probe decisions. For each panel the selector knows which prompt is used at each slot, in the same sense as in 414. Report the fixed vote also. Fit the same rule on the three greedy calls from three disjoint triples as a reference. Include its individual means and submitted accuracies. Account for inference as the average cost of three calls, report how much generation was needed for evaluation, and distinguish training D from training M. Use all three existing adapter pairs at 7B and at 1B. Keep assignment, public replay and selection ahead of new answer grading, saving a receipt. This is exploratory development. It does not create new questions.

### Questions

The primary quantity at 7B is the M-minus-D training effect under the six allocations without replacement, less the M-minus-D training effect under shared memory. Use retrieved examples and report reach and submission. Also report the effect of changing only the coupling for each of D and M. Keep separate which version works better and how its advantage changes. Compare to arbitrary examples and 1B, averaging draws by question before resampling development databases. Verify exactly unchanged per-slot answers, cost and single-call accuracy, and show how the effect on submissions separates into grouping and missed available answers.

The earlier difference MJK versus MCE can now be decomposed. First replace two greedy calls by stochastic calls on those same disjoint triples (first column from M, second from J, third from K). Average over permutations in a separate step, reuse one triple across the calls, then return to the first triple. Report these steps even when the total difference is small. Under a true explanation by the dependence of memory contents alone, the third step should account for much of the change. One alternative is that training changes the sensitivity of greedy and stochastic decoding to examples. This can produce a large change on the first step with a small effect of memory reuse.

For context, an artificial statistic for three random groupings is easy to compute. If the row choices in all columns are drawn independently with replacement, the probability of no correct answer is the product of the three fractions of incorrect rows. Report that reach as an intermediate reference. This assumes only independent randomization over fixed outputs. The selectors on the two primary designs are not fit on this alternative.
