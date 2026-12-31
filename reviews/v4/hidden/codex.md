# Decision memo: protect the causal result, test the collection hypothesis separately

## 1. Recommendation

**Retain the one-token paper. Pursue C as a separately gated research program. Do not build a paper around B yet.**

The strongest scientific observation remains that changing credit at the first divergence between *correct* solutions can reverse downstream errors despite opposing assignments throughout the continuation. The contrast between 456 distinct affected problems and two after delaying the intervention is compelling. Those are counts across opportunities, not per-fit failure rates. The distinction between identifying a powerful mechanism and establishing its importance in actual collections is intellectually valuable. Preserve it.

The strongest new observation is arguably **the failure of transfer**, not the spectacular reversed-number gaps. Historical tie calibration reduced accuracy in all six teacher–workload cells, while ordinary two-order pooling improved every point estimate. This undermines an attractive, actionable hypothesis about diagnosing selectors using verified successes.

I would not currently advocate highlighting the combined research as a standout ACL paper. The controlled training result is considerably closer to that standard than recognition-2. The collection results in the protected paper—3.2 points for Qwen and an uncertain 0.8 for OLMo—leave the consequential question open.

## 2. Trying to kill 215/215

The APPS result is an excellent illustration of a bad audit, but not yet a discovery about learning.

- **Ordinary consistency already finds it.** The transition table is 182 correct twice, 21 wrong twice, and 33 switches in each direction. The signed difference vanishes; the absolute disagreement is 24.5%. Comparing selected candidate identities across ordinary orders detects every switch without reversing numbers or even obtaining grades.
- **The decomposition is arithmetic.** The +41.3 and −41.3 components follow from the two observed gaps. They do not identify competing internal mechanisms. Reversed numbering invites ordinal interpretation, index-binding failure and response-token preferences. Qwen’s unrestricted-token result rules out one scoring artifact, not these explanations.
- **Proposer imbalance matters.** Phi-4 supplies 252/269 winners. The 29/31 split among its successes rules out simple cancellation between proposers, but not reliance on recognizable style or confidence. On the complete filtered workload, even perfect selection gains only 17/738 over Phi-4. Two-order pooling does not beat that solver.
- **Correctness cues are cheap.** The MATH parseability and length controls outperform the readers on the original comparison. APPS’s 49 switches among 189 executable pairs are better evidence, but execution does not eliminate visible examples, superficial defects or memorization. The public recognition disagreements establish task dependence, not inaccessible mathematical knowledge.

The most dangerous explanation is that ordinary switches are **prompt-specific, near-boundary decisions whose directions have no stable, learnable relationship to content**. Familiar positional bias, post-training shortcuts and shuffling already explain much of the surrounding story.

There is nevertheless a useful quantitative bridge. Under one fair acquisition coin per APPS conflict, the expected accepted count is 215. Only 33 of those expected acceptances come from switchers, whose accepted orientation is forced. Thus approximately 15.3% of expected accepted singles carry this particular deterministic exposure—not 24.5%. Whether those exposures teach anything coherent is the interesting question.

## 3. The comparison that would change my mind

**Train on identical verified records with identical position counts, varying only which records receive which positions. Test whether that changes correct writing under a new proposer mixture.**

I would execute it in two stages.

**First, a cheap falsification experiment.** Collect fresh, disjoint programming problems with comparably capable proposers, including same-generator pairs. Grade independently using withheld tests. Randomize ordinary presentation; query the opposite order for auditing only. Include explicit tag retrieval, letters, unnumbered copying and alternative instructions as binding controls.

On discovery data, fit a predictor of *which physical slot wins when the teacher switches*, using order-independent question and candidate features. Freeze it. Test on unseen problems and proposers against source, length, formatting and difficulty controls, plus a small target-domain audit of ordinary accuracy and consistency. Do not let the predictor see both target decisions.

My proposed stop rule: abandon this transport hypothesis if, with adequate precision, the predictor cannot reach 60% balanced directional accuracy and improve materially over the mundane controls on complete, executable conflicts. This is a research-investment gate, not proof that a neural student cannot learn the dependency.

**Then, the causal experiment.**

1. Retain the independently verified choices from randomized acquisition. Train writers to produce the selected solution bytes, not indices or order-dependent rationales.
2. Construct a minimum-change balanced arm by randomly relocating surplus target positions within prespecified source, grade-pattern and length strata. Construct its counterfactual by permuting target-position assignments among accepted single-success switchers within those strata. Leave everything else unchanged. Include untouched logs and ordinary full shuffling as references.
3. Match stems, proposals, failed candidates, target bytes, tie treatment, token weights and updates. Randomize permutation replicates and pair training seeds. This identifies the effect of rendering accepted records, **not** changing which records survive acquisition.
4. Primary outcome: paired difference in execution-verified writer pass@1 across **all incoming problems** under unseen proposers, averaging ordinary orders. Compare against unaided writing, the strongest proposer and a non-oracle two-order inference procedure. Estimate uncertainty across independent problem clusters and training replicates, including collection variation.

I would preregister a meaningful win as at least two absolute points from breaking the dependency, with a 95% interval excluding zero, replication in two independent student families, and no consequential original-distribution regression. Also predict *which errors move* using the frozen directional predictor.

## 4. Immediate priorities and the outstanding-paper ceiling

Run the cheap transport test and the protected paper’s inference-time comparison now. Keep the 34-fit pilot closed. Do not spend the next GPU allocation enlarging reversed-number tables, rescuing failed support thresholds, or rewriting historical rationales of uncertain validity.

My higher-upside follow-up is surgical: randomize the prompt order supplying loss **only at the first divergent target token**, versus only afterward, on naturally collected verified records.

I would advocate Outstanding Paper consideration if ordinarily balanced verified collection produced prospectively predictable failures under solver replacement, matched reassignment reliably repaired them across families and an independent realistic procedure, and the first-token intervention recovered most of that repair while the continuation intervention did not. That would connect collection, mechanism, prediction and practical correction. It would explain something substantially deeper than why selectors dislike permutations.
