# What would earn an Outstanding Paper nomination?

31 December 2026 UTC · [Claude Opus 5.5 High](claude.md) · [Codex GPT-6.3 Astra xhigh](codex.md) · [Previous review](../README.md) · [Protected submission](../../../../paper/safe-submission/README.md)

**Both would nominate a paper that discovers where training on correct solutions teaches a model to follow wrong advice, then uses that discovery to prevent more errors than shuffling and redrawing answers.** Neither would nominate the new direction on current evidence. Both consider a convincing causal discovery alone oral material. Their judgments concern a prospective study. The saved manuscript was not rescored.

| Hypothetical evidence | Claude | Codex |
|---|---|---|
| A. Independent replication on natural lists, a causal test at fixed depth and predicted mistakes on new problems | Oral only | Oral only |
| B. A plus a remedy that beats strong ordinary alternatives on all incoming questions from unseen proposers in two domains and two student families | Nominate | Nominate |
| C. B plus a faithful intervention in an independently used pipeline and a larger student or different adaptation method | Nominate | Nominate |
| A plus a data-only forecast of trained bias across unseen collections, without a superior remedy | Nominate if predictive beyond simple counts | B is the minimum in this memo |

**Aim at B.** The common threshold is an explanation that lets a practitioner train a better model. C would strengthen the paper if B succeeds. Neither adviser would substitute scale for the missing comparison.

## Two competing explanations

The [saved paper](../../../../paper/extensions/training/opening.tex) shows that a single decision between two correct programs can govern subsequent mistakes. Real lists have many alternatives. On [released math lists](../../../../paper/extensions/training/lists.tex), changing only the first disputed label barely moved the order gap, by 0.5 and 0.6 points. Moving passing solutions while retaining the entire recorded reply had much larger effects on longer lists. On a separate 256-list panel this **reduced** the order gap while mean accuracy over the two extreme placements **fell** by 4.4 and 3.6 points. Optimizing invariance alone could make the system worse.

- **Claude's bet.** A few tokens where correct continuations diverge teach the preference. The toughest alternative is that any equally hard token has the same leverage. The [new frozen-model comparison](../../../../results/v4/late-choices/README.md) weakens after matching difficulty.
- **Codex's bet.** Training on a long continuation can reinforce which proposal to trust even after the prefix identifies a single reply. If that survives, it would challenge a simple extrapolation from the two-program study. A large total effect over thousands of tokens says little about the effect per token.

**The paper question is where training creates reliance on a proposal and whether changing those particular updates prevents future mistakes.** A later-token effect is one possible answer. Both agree to follow the evidence if the continuation proves more important.

## How to read the 24 fits in progress

The [locked pilot](../../../../prereg/v4_split_complement.md) uses **historical development data**. A split is a step where two passing solutions still match the recorded prefix and offer different next tokens. All four arms preserve target tokens. At selected steps the optimizer sees a list in which passing solutions trade places. Define G as accuracy with the sole passing proposal first minus accuracy with it last. Write L, F, S and R for G under the logged display, the full exchange, the exchange at split tokens alone and the exchange everywhere else.

- W = L − F asks whether the display matters. D = R − S compares the two interventions. The average effect of exchanging split contexts across the two settings of the other factor is (W + D)/2. The corresponding effect elsewhere is (W − D)/2. They add to W algebraically. Inspect all four simple differences and the interaction. This identity says nothing about a unique causal share.
- Apply the [existing decision](../../../../prereg/v4_split_complement.md#stop-rules) unchanged. Strong support requires positive lower bounds for W and D per family, D positive in every seed and both simple split effects positive. The pilot pools first and later splits. Even a win would leave open whether the 315 later splits do anything.
- **Precision warning.** The 139 known multiway questions were chosen after a large effect appeared. At nominal historical variability, [80% detection](../../../../results/v4/split-credit/README.md) takes about 15 points in Qwen and 22 in OLMo. An inconclusive result supplies no upper bound of 15 or 22 points. Use the observed intervals.

| Pilot finding | Next allocation after feasibility checks |
|---|---|
| Splits dominate | Replicate on fresh lists with a matched placebo. Separate first-only and later-only credit before making a later-decision claim. |
| Complement dominates | Compare the suffix **after** the reply is unique among all displayed proposals, including failures, with the remainder. Separately track the shared opening and positions where only failing alternatives remain. Target the suffix in the repair test if it wins. |
| Families disagree | Run the same factorial on the same fresh examples in both families. Test the difference between effects directly. Add a preselected third family if the interaction persists. |
| Uncertain | Re-estimate W on a fresh collection. If material, power one fresh comparison. If its upper bound excludes a worthwhile effect, stop on that collection. Spend no extra seeds on the 139. |

## Recommended experimental program

This is our synthesis of the two memos. It specifies proposed pursuit thresholds and costs. A separate preregistration, feasibility check and sampling plan must precede new outcomes. The active pilot and earlier reserved tests keep their original rules.

### 1. Find fresh problems and check that the display matters

Start with **MATH**. Keep official splits intact, quarantine known stems, cross-source duplicates and existing reserves, and hold out 15% of eligible training groups for design and precision. Verify the key, audit apparent ties, and report every rejection. Use a grader separate from the collector. Screen natural four-proposal sets from Llama 3.1 8B Instruct with a Mistral Small 24B collector choosing before grades are revealed. Accept a passing choice without imposing a preferred slot or enriching ties. This creates a new research collection. It cannot establish what a historical trainer learned.

Use **Qwen3-8B and OLMo 3 7B** as students. Keep the existing adapter recipe initially. Freeze exact available checkpoints and generation settings before collection. Evaluate on original-source traffic and a separate shift, provisionally two proposals each from held-out Gemma 3 and DeepSeek-family solvers. Keep the native dispatch order for utility. The controlled evaluation also moves the sole passing answer to first and last.

For **code**, prioritize previously unused LiveCodeBench releases as a temporal evaluation and screen disjoint, executable training data. Claude excludes APPS. Codex proposes APPS train and test. Treat APPS as conditional on a new eligibility and grading check. Our prior [screen](../../../../results/v4/recognition-2/code_screen_lines.json) retained 227 standard-input training groups and reproduced 27 of 32 reference checks. The [registry](../../../../results/v4/recognition-2/registry.json) flags 4,986 of 5,000 APPS test rows for cross-split overlap. Count distinct problems across sources and partitions, document exclusions, and validate on clean references. Do not count a second dataset name as independent evidence. If reliable code support is inadequate, resolve that before committing to a two-domain claim.

**Start with 12 math development fits if feasible.** Compare logged and fully reflected passing slots, two students × three paired seeds. Aim for at least 600 fresh multiway sole-pass problems for this diagnostic, subject to actual support and power. Fix the predicted sign on design data. Pursue W ≥10 pp with positive lower bounds in both families. Stop for that collection if a precise upper bound rules out 5 pp. Keep intermediate cases unresolved. This screen uses no confirmation outcomes.

**Check support before fitting.** The earlier registry counted at most 6,725 previously unused MATH training groups before current exclusions. A 15% design sample would have at most about 1,009. With four independent draws per question, each with the same conditional pass probability p, the probability of exactly one pass is 4p(1−p)³. Its maximum is 42.2% at p = 0.25. That gives at most about 426 expected conflicts in the design sample under this model, even before other filters. Measure the observed yield on a small pilot. If necessary, enlarge the development partition prospectively, keep training and screen stems disjoint, and check the remaining support for confirmation. Never fill a quota with test examples or repeated presentations.

### 2. Isolate what the model learns

On independent collections, assign one uniform permutation among passing slots per list, shared across arms. This is a direct test of a usable training policy. The screen above tests reversal. Report the whole-permutation contrast again because it is a different treatment. Choose a region H from the pilot before seeing these outcomes.

| Arm | Display supplying loss inside H | Display elsewhere |
|---|---|---|
| Logged | Recorded | Recorded |
| Local | Permuted | Recorded |
| Complement | Recorded | Permuted |
| Whole | Permuted | Permuted |
| Placebo | Recorded | Permuted at matched control positions only |

Fix target strings, prefix histories, loss denominators, steps and seed pairs. Match placebo positions prospectively within examples on count, depth and unadapted token loss, reporting any residual differences. If a long suffix cannot be matched to the shorter remainder, keep the full comparison and compare equal-size sampled subsets separately. Unmatched support limits any claim about particular token types.

Require a meaningful whole effect, aligned effects at both settings of the other factor, consistent seed direction and a local advantage over placebo. Target **at least 5 pp** for the oriented complement-minus-local gap with adjusted positive lower bounds in both families. Compare actual gap reductions, so that a smaller G under Local is a larger reduction. Use an explicit equivalence margin to conclude the placebo does just as well. If matched hard tokens work equally well, drop the special role of decisions. Report absolute success in every order.

### 3. Test whether the result extends beyond copying

Train six matched histories on small executable Python tasks. At the same late step, keep the target bytes, competing digit and local context fixed. Cross which position receives credit with three kinds of rival.

1. A rival still agrees with the prefix and passes.
2. The same rival fails under a changed, visible requirement. Verify comprehension independently and counterbalance the specification and other alternatives to preserve pass counts.
3. A rival offers the same digit but an earlier difference already rules it out.

Keep the early preference fixed and test whether later credit can overturn it. Measure half the gap difference between opposing histories on unseen conflicts. Compare active versus already excluded rivals, and separately test a meaningful difference of 3 pp between active passing and failing rivals. If both live rivals behave alike, the evidence supports competition without establishing recognition of correctness. A persistent response to excluded rivals favors the continuation explanation.

Then give the student **two new programs and a new input**. Neither program's output may occur in the prompt. Predict the exact wrong value beforehand, vary the input and swap order. Report free-generation errors, task accuracy and unaided success on every eligible problem. Correct execution after position-based selection remains a possible explanation. This test rules out verbatim copying of the final value.

### 4. Test whether the discovery changes a training decision

Freeze one remedy on development data. Prefer the local permutation above because it has a matched whole-display control. If splits dominate, an additional low-cost candidate averages the next-token loss over surviving passing answers at **every** split on logged prefixes. Compare the same rule on sampled prefixes to isolate which histories receive updates. A full-answer draw already shares first-decision credit in expectation.

- Compare with Logged, Whole, uniform complete-answer redraw, full display shuffle with target fixed, and **redraw plus shuffle**. Include unadapted and unaided models, fixed solver priority, majority or visible-test fallback, and two-order inference at a stated serving cost. Never use hidden grades to choose the deployed answer. Charge routed training for both contexts and give simple methods comparable GPU time.
- **Primary endpoint** is verified accuracy on all incoming shifted problems in natural order, equally weighting domains. Keep no-pass, multiple-pass, malformed and truncated cases. Require an observed **≥2 pp** gain over the strongest ordinary remedy in each student family, simultaneous paired lower bounds above zero, positive direction in each domain and exclusion of a loss exceeding 1 pp on original traffic. Compare to every locked cheap baseline or choose on independent development data. Report compute, natural means and worse-order performance separately.
- Claude's table also asks for ≥2 pp better worse-order accuracy. Its verdict explicitly requires mean benefit. Track both, with natural accuracy primary. A smaller position gap alone fails. A precise upper bound below +1 pp against shuffled redraw would end Codex's nomination case.
- If only the mechanism survives, retain the causal paper and consider Claude's alternative. Lock a statistic from training data, predict direction **and size** of W on new collections, and beat first-slot rate, length and simple copy statistics. Hold out entire collectors. Three collectors × two domains is a feasibility study with very few independent units. Rank correlation alone cannot establish calibrated magnitude. This would still leave Codex's criterion unmet.

### Resources and stopping

The initial spend is proposal generation, grading and estimation of support, followed by the 12-fit screen if feasible. With two families and six paired collection–seed blocks on mixed-domain banks, the proposed five-arm design costs 60 fits. Three new ordinary baselines add 36. The six controlled histories at four paired seeds add 48 shorter fits. **156 fits including the screen** is a planning illustration, excluding the 24 already in flight. Separating first and later decisions adds 24. A different remedy, third student family, training-budget controls or separate domain fits would increase the cost.

Lock the remedy, data, power analysis and comparisons before common test scores are opened. Use paired collection draws and resample evaluation groups separately from training blocks. New draws over the same training stems condition inference on those stems. Keep interim decisions on development data or fund independent confirmation after selection. Gate larger students and faithful [native reproduction](../../../../PAPER_V4_EXECUTION.md) on evidence for B. No new jobs, reserve access or manuscript edits follow from this review.

## How much independent data would this take?

The number of eligible conflicts is one constraint. Precision on the full workload is another. Here is a planning calculation, conditional on fixed systems and one paired binary grade per independent problem. Let q be the probability the two policies disagree in correctness. The variance of the paired difference is q − δ² for a true difference δ. With 80% power the approximate counts are

| Hypothetical q | Detect +2 pp vs zero, two-sided 5% | Exclude a loss of 1 pp at true parity, one-sided 5% |
|---|---:|---:|
| 5% | 974 | 3,092 |
| 10% | 1,955 | 6,183 |
| 20% | 3,917 | 12,366 |

The columns use the ceiling of (1.960 + 0.842)²(q − .02²)/.02² and (1.645 + 0.842)²q/.01² respectively, using unrounded standard normal quantiles. These are illustrations for one comparison. Detecting a positive effect when the truth is +2 pp differs from having 80% probability that a point estimate also clears +2 pp. Estimate discordance, fit variance and correlation of endpoints on development data. Simulate the **joint** decision with repeated stems, paired fits, banks and multiplicity before allocating confirmation. Target at least 80% joint power at specified alternatives above the pursuit floors. More orders or generations cannot fix a shortage of independent problems.

## Review provenance

[Role](ROLE.md) · [Questions](REQUEST.md) · [Manifest](manifest.json) · [Verifier](verify.py). New independent CLI sessions with replacement instructions. Both saw the same ten source files at [db62a734](https://github.com/shrenikbhansali/agent_replay/tree/db62a734), plus only their own earlier answer. Neither used external tools. The two memos are preserved as received. Run `python3 reviews/v4/branches/outstanding/verify.py` from the repository root to check the evidence, role, requests, transport payloads and responses. These are simulated reviewer recommendations for hypothetical results. This exercise supplies no blind manuscript score or award probability.
