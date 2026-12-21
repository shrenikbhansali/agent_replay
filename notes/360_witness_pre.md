# The same verified answers, taught with different programs

December 17, 08:52 UTC. [Setting](359_classes.md) · [Baseline](354_results.md). The pilot baseline and witness counts have been seen. Use the 7B B four-action log. Admit only the 3,016 successful questions. On each, deduplicate SQL by the exact extracted string. Keep every script having the same ordered answer as that submitted. The submitted query is the first alternative in the memory. Keep the order of the 3,016 tasks exactly as in B all. Reuse the paired schedule for 192 optimizer updates at batch size 16 from study 354 and its seed 3541. No prompt changes in either training or deployment. Use one fresh program from the trained 1B or 7B and the unchanged 349 local interpreter on the same development set. Audit memory records against the public execution equality labels and the actual submitted answer. Any reference-free scripting and scoring costs count separately.

### Baselines

1. Actual submitted query, the unchanged 354 B all arm.
2. Shortest and longest answer in model tokens. Ties by first available. Deliberately measure possible harm.
3. Uniform within the set of distinct scripts, one sample per approved request, fixed by original request ID and a shared seed. A separate variant samples afresh per presentation when we test multi-epoch schedules.
4. Easiest and hardest using **the recipient's initial mean next-token negative log probability** of each answer under the exact training prompt, including EOS. Include maximum full-sequence probability. Cross-score 1B and 7B likelihood on the same bank. No reference-based ranking.
5. For a direct test of student dependence, give each recipient the other model's easiest examples. Check that inputs and targets match for shared choices and retain exact token counts.

### What is in a choice?

Most public training answers will have once been proposed by an LM using a related prompt to the student's. A likelihood estimator can favor reproducing that style. The question is which skill is learned. Inspect empty output cases, new wins outside the four original proposals and performance by database. Hold the harness fixed initially. This phase precedes attempts to optimize the student and harness together. We are studying fixed collected approvals and make no claim that having a standing memory of the initial order alone predicts future class membership.

Primary pilot contrasts are selecting the easiest, hardest, shortest, longest and uniform witness rather than the submitted query. Report paired differences and 95% intervals clustered by database. Include different declarations of length and likelihood, including total instead of mean likelihood. Development exploration requires further seeds and independent benchmarks for confirmation. Check approximation of the 354 update at identical tokens. No tuning on reserves.
