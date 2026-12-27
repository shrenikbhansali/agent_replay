# Four proposals, a new member, and a high bar for selection

27 December 2026 · Development plan. The proposal-level grades and simple baselines are known. No four-way v4 selector outcomes have been measured at the start of this experiment.

**Question.** Does history matter in a selector that is actually worth using? The most important alternative is that the dependencies arise in poor readers, or that execution and a well-chosen single solver make learning unnecessary.

### Design

Use the BIRD training-derived panel and chronological LiveCodeBench development. Preserve every request, even when no proposed solution passes. The incumbent is Granite 8B. Three unchanged sources supply the other proposals (OLMo 3 7B, Qwen3-8B, Phi-4). Test two replacements per domain, Mistral Small 24B in both plus Gemma 4 12B on BIRD and OLMo 3.1 32B on LiveCodeBench. None of the replacement models participates in training. Test each possible slot, using rotations of a deterministic random ordering of the three constant partners on each question. Keep the same permutations under every replacement. Test a longer list only if coverage warrants it.

Train new LoRA readers starting at 7B and 8B. Include the unadapted reader. Test a larger reader on promising panels. Within each task sample up to 768 eligible SQL or 256 eligible Python problems, using a hash of the seed and problem ID. Require at least one valid answer for list supervision. Include exactly the same complete prompts in a seeded random order and its reversal in each update for every list policy. Drop a question in both orientations if either prompt exceeds 3,584 tokens. Retain the full evaluation prompts.

- **First and Last** reward opposite ends of the passing subset. For a pair of reversed displays, each policy gives the exact same two solution identities the same total credit, including when three or four pass. A middle passing solution can be ignored by both. The target digit counts can change. Check the identities and tokenized inputs explicitly.
- **Crossed** splits equal credit between the two endpoints on each display. **Uniform** shares credit across *all* passing answers. **Set** maximizes the aggregate probability of passing. The latter two can change which solving strategies get credit when more than two pass. A set containing every index gives zero signal for the set objective.
- **Independent verification** uses the same sampled problems and the same pass flags. Train a yes/no classifier per candidate, and rank by the probability of yes. It consumes twice as many examples as two views of a list. Count its training tokens and forward passes separately. Include an untrained version. It is order-invariant by construction.

Run a one-seed screen. Replicate strong results with independent training seeds before generalization. A pinned slot or the best policy on a reused development panel is descriptive. Use the complete public development panels of BIRD and Spider for a test of a chosen policy on new databases. These are historically used questions. Select comparison policies before looking at their new outputs there.

### Tests and competitors

Report each slot and the uniform average, the change at the same slot, and the First versus Last interaction between slots one and four. Include item-level choice consistency and all six pairwise slot differences. Compare probability averaging after aligning each proposal to its own identity across rotations, charged as four reader calls. Run with and without a common mask for queries that did not execute or programs that failed public tests. Missing feasibility evidence leaves all candidates eligible. No hidden test result, gold label or execution match is visible to the reader.

Show every single solver including the best in hindsight, rank by a separate calibration pool when available, and compute an execution or public-test fallback in fixed priority orders as well as a leave-one-cluster-out comparison. Show a vote over SQL execution results. A perfect selector provides a ceiling. Never present an order chosen using evaluation outcomes as a deployment rule. Use paired cluster and seed intervals with the best feasible baseline and include latency and token costs. Keep policy comparisons separate from true tie interventions. A drop in slot dependence without a gain in performance or decision quality is insufficient for a method claim.
