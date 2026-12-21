# What should an agent learn once, and what should it keep trying differently?

**Experimental program and paper strategy · 19 December 2026 · v1 · Internal**

**20 December addendum.** [Benchmark choices, published protocols and replay controls](BENCHMARK_AUDIT.md) refine the program below. Keep interactive transfer primary, calibrate conventional rehearsal on TRACE and SuperNI, and verify realized budgets on each channel. [Live experimental record](CAMPAIGN.md).

[Decision](#decision) · [Paper stories](#paper-stories) · [Evidence](#evidence) · [Formal questions](#formal-questions) · [Method](#method) · [Campaign](#campaign) · [Evaluation](#evaluation) · [Operations](#operations) · [Paper plan](#paper-plan) · [First batch](#first-batch)

**Reading paths.** For the scientific bet, read [Decision](#decision) and [Paper stories](#paper-stories). For an implementation session, start at [First batch](#first-batch). For a go/no-go review, use [Evaluation](#evaluation) and [Paper plan](#paper-plan).

## Decision

Pursue **continual learning of complementary agent skills**. The highest-value result would be a prospective demonstration that learning a skill changes **which future attempt is worth making**, followed by an agent that uses this fact to change both how it learns and how it searches. Make final task success across the whole stream the test of the method. Use semantic analysis of language instructions to explain the effect.

The motivating puzzle is simple. A successful solution can become a training target, a retrieved demonstration and a rule in the runtime procedure. Each use could be helpful in isolation. Together they might cause three attempts to make the same mistake. They might also reinforce a difficult skill. We need to predict which happens, on which requests, and when that prediction changes after learning.

**Illustrative case, invented for design.** An agent learns to translate “customers who placed an order” into a join. Later it sees “customers who placed an order in *every* quarter.” Three executable queries all check for *any* order. A fourth prompt that merely changes table aliases adds no value. A procedure that asks for a counterexample quarter might recover the right interpretation. The program should tell us whether the earlier update caused this pattern, whether another memory could have helped, and whether a learning agent can discover the missing check from ordinary feedback. The same distinction arises when a tool agent must verify eligibility for *every* item before changing a reservation.

### Portfolio and stopping order

| Priority | Investment | Deliverable that changes the decision |
|---|---|---|
| 1 | Test the failure mechanism under enforced validity and matched prompts | A reproducible change in the meaning of attempted solutions on fresh language tasks, or a narrower explanation |
| 2 | Intervene on where individual skills are learned | A prediction of which future procedure will gain or lose value when an experience enters weights, memory or the harness |
| 3 | Build a learner that can act on those predictions | A cost-matched gain on unseen streams over the best fixed recipe and an adaptive baseline |
| 4 | Let the agent create its own candidate procedures | A measurable gain from changes outside the initial menu, with the editing cost included |
| Parallel, bounded | Test whether the measurement protocol itself is useful across agents | A portable evaluation suite with executable counterexamples and an independent replication |
| Separate | Retain the finite-queue inference work | A methods paper if it improves the risk–utility tradeoff against strong experimental designs |

The minimum coherent paper is a causal study with a prediction that works on fresh data. The preferred paper also has a useful learning algorithm. Pursue autonomous self-improvement only if the evidence reaches that level. Keep the skill and forward-transfer focus distinct from personal history, deletion, user unlearning and retention benchmarks. The two other ICML projects remain separate under the [private scope assessment](SEPARATION.md).

Everything below the evidence summary is a proposed design unless explicitly attributed to a completed study. Numerical gates are research decisions for this project. Freeze final analysis plans before confirmatory runs. This document does not start a run or open a reserved split.

## Paper stories

Choose one lead story using development and independent replication evidence **before** opening the final test. A negative primary result stays visible if a secondary story becomes interesting.

| Story and working title | Scientific wager | Evidence required | What would defeat it |
|---|---|---|---|
| **A. When Learning Makes Agents Search Less** | Training on demonstrations can cause multiple attempts to converge on the same wrong interpretation. | Matched calls, valid outputs, contrastive language examples, blind error coding, replication outside SQL and a successful intervention on the proposed cause. | Only parse failures change, or errors shift without increased concentration on one mistaken meaning. |
| **B. Where Should an Agent Learn a Skill?** | The future value of writing a skill to one component depends on what the other components already do. | Randomized placement of the same verified skill, held-out compositions and a predicted crossover between at least two placements. | Writing everywhere or always replaying successes dominates within the same real budget. |
| **C. Learning Which Attempt to Make Next** | The optimal search policy moves after the model learns. A controller conditioned on that change can exploit it. | Forward predictions before labels, changing policy rankings, cumulative gains and equal-cost comparisons to adaptive sampling and routing. | Difficulty, confidence or static diversity explains the gains. The controller wins before costs only. |
| **D. Can a Learning Agent Rewrite Its Own Search Procedure?** | The agent can create a reusable check or strategy for a missing skill and continue improving the procedure that proposes edits. | Versioned executable edits, unseen tasks, fixed-editor and shuffled-edit controls, independent replication of more than one improvement cycle. | All gains can be recovered by choosing from a human menu, increasing calls or keeping the editor frozen. |
| **E. Measuring What an Agent's Second Attempt Adds** | A standard evaluation misses predictable changes in which requests an agent can solve. | A reusable battery whose measurements predict failures or reverse consequential deployment choices across outside systems. | It only reorders our own checkpoints, or a conventional success and validity breakdown predicts equally well. |
| **F. Can a Trial Train Its Own Challenger?** | A delayed release of feedback can make useful inference possible during learning. | Independent theory review, nontrivial harmful updates, risk-matched service comparisons, plausible deployment assumptions. | No realistic regime where the guarantee changes a useful decision net of exploration. |

**Preferred narrative.** Start with A, identify an actionable cause through B, and fix it with C. D is a separate high-risk branch. E is worth a standalone paper only with outside-system evidence. Keep F separate from the language paper. If A fails but B and C succeed, lead with positive skill transfer and conditional allocation. Avoid the word “collapse” in that case.

### Novelty and scope

The [literature review](ACL_REVIEW.md) contains the broader comparison. Recheck each neighborhood before locking the claim and again before submission, recording versions, task overlap and which baselines have runnable code.

| Existing result | Obligation for us |
|---|---|
| [HaMo](https://arxiv.org/abs/2610.34724) couples experience cards with training. [Co-Harness](https://arxiv.org/abs/2607.22688) alternates harness edits and model updates. | Compare against both training with retrieved experience and alternating edits. Establish why the use of the same experience across components matters. |
| [Adaptive memory management](https://arxiv.org/abs/2607.13591) controls retrieval as the task progresses. [Experience reuse](https://arxiv.org/abs/2604.27003) studies representation and organization. | Include a controller that adapts memory alone and a procedural-summary store. Show what changes when the weights also evolve. |
| [Learning Stratified Policies](https://arxiv.org/abs/2611.23154) trains complementary LoRAs. [QuasiMoTTo](https://arxiv.org/abs/2607.01179) changes dependence while preserving marginal samples. [Adaptive sampling](https://arxiv.org/abs/2608.03961) varies per-query compute. | Include complementary training, dependence-aware decoding and confidence-based stopping. Our candidate contribution is predicting how their usefulness changes along the learning stream. |
| [Coverage shrinkage](https://arxiv.org/abs/2605.17026) and [limitations of pass@k](https://arxiv.org/abs/2610.07405) already separate accuracy, coverage and diversity. | Identify the changed interpretation, test the cause at fixed budget and measure whether the correct answer reaches the user. |

This is a novelty hypothesis. A matched factorial table or an architecture consisting of three familiar components would be a thin main contribution.

## Evidence

The table distinguishes observations from the extensions we still need. SQL numbers use a local development evaluation built from the training source. The 1,244 familiar questions across 28 databases have been used repeatedly. Multiple decodes, permutations and optimizer draws do not enlarge that question set.

| What we know | What we still need |
|---|---|
| [390](notes/390_results.md) at 7B found +1.58 points per call, −3.38 coverage and −2.01 submitted accuracy after demonstration training with different prompts. Repeated retrieval gained 3.62 submitted points. | Separate prompt, decoding and validity. Establish that learning redirects which meanings are attempted. |
| [420](notes/420_results.md) reproduced the submission crossover on tool graphs at 7B. Individual attempts worsened under different prompts. [413](notes/413_results.md) found a smaller interaction at 13B. | Replicate using real execution. Tool count and exact graph match simplify the existing task. A universal reversal already conflicts with smaller-model evidence. |
| [439](notes/439_results.md) regrouped fixed answers. Different retrieved sets gained 3.92 submitted points under direct training and 0.55 under demonstration training. The interaction was −3.37. Random examples retained −2.70. | Explain the strong random control. In the all-executable subset, only −0.78 points of the −4.15 coverage interaction remain as a contribution on the full denominator. |
| [458](src/cross458.py) found a −1.70 point coverage interaction between mixing trained versions and splitting memory. Per-call correctness stayed at 46.43%. The combined vote scored 54.20%, versus 54.31% for a simple direct greedy alternative. | Beat the strongest affordable fixed procedure. Show that an agent can predict the overlap without observing all alternatives. |
| [418](notes/418_results.md) improved 7B from 45.18% to 59.43% using all approvals over three rounds. The full archive received much more training. [410](notes/410_results.md) found no gain from editing the library and updating its use over the unchanged agent. | Match steps, tokens and storage. Demonstrate an actual advantage from revising an executable procedure. |
| [448 and 459](notes/448_results.md) improved the frozen teacher by 304 solves on average, exactly tied with switching all eligible remaining disagreements. The student-only three-way interaction was +0.51 [−0.98, 2.01] at 7B. | Establish whether training and memory affect the best search procedure. In 459 the harness contrast was selection versus voting. There is no established three-way synergy. |
| [437](notes/437_results.md) found a simple density policy stronger than the joint model in ALFWorld. [455](notes/455_repetition_pre.md) rerandomized existing episodes. [432](results/skills/spider/learn348/pending432/elections/truth/service.csv) lost net solves despite useful pending gains. | Keep simple domain heuristics, all pilot costs and actual new environments in the comparison. [454](notes/454_household_pre.md) is unfinished and has no outcome claim here. |

![Study 439 measures submitted accuracy. Study 458 measures coverage before selection.](notes/458_comparison.png)

## Formal questions

### What changes during continual learning?

At block $t$, the agent has trainable parameters $W_t$, an external store $M_t$ and a versioned procedure $H_t$. For each natural-language instruction $x$ and current environment state, $H_t$ decides which model version to call, what to retrieve, whether to request a different interpretation or repair, when to stop and which action to commit. The environment supplies ordinary observations during execution and a terminal verdict $Y$ on the one committed solution or trajectory. The learner sees no evaluation labels for unchosen alternatives.

At the boundary the agent can train on its own verified outputs, write or reorganize memory and revise its procedure. Store the old and new states separately. A **skill** is a reusable decision about language or action that can be correct across distinct entities and environments. Examples include universal quantification, temporal ordering, prerequisite checks and conditional exceptions. A **skill family** groups instances needing that decision. Define these families before looking at gains. Gold family annotations are evaluation-only unless a baseline is explicitly given them.

### Separate four outcomes

For a fixed request and a proposed set of $k$ attempts, let $Z_j$ be hidden correctness and $V_j$ be observable validity. Let $S$ denote correctness of the one selected answer. Use offline labels only for analysis where full grading is possible.

$$
A_k=\frac{1}{k}\sum_j Z_j,\quad C_k=\max_j Z_j,\quad
D_k=\sum_j Z_j-C_k,\quad L_k=C_k-S.
$$

Then $S=kA_k-D_k-L_k$ if selection returns one of these attempts. Count any newly generated repair as an attempt. $D_k$ measures redundant successes, while $L_k$ measures missed opportunities. The increment $C_j-C_{j-1}$ identifies where an additional attempt first succeeds. More redundant successes can coexist with completely different successful reasoning. Report repeated **wrong interpretations** separately. For interactive episodes evaluate actual outcomes and costs. Only define counterfactual coverage when the evaluator can restore the same starting state without leaking information.

### Two controlled comparisons

**Training by memory assignment.** Train D directly and M with demonstrations, matching approved targets and order. For one fixed model, request and seed generate a three-by-three matrix with three disjoint example sets as rows and one greedy plus two sampled calls as columns. Choose a row uniformly for all calls, or a permutation of rows across columns. Exact averaging over the three rows versus six permutations preserves each slot's empirical distribution. For an outcome $f$, estimate

$$
I_f=(f_{\mathrm{M,split}}-f_{\mathrm{M,shared}})
    -(f_{\mathrm{D,split}}-f_{\mathrm{D,shared}}).
$$

The sign predicted from prior work is negative for coverage. A negative value says that varying memory helps less after training with examples. It does not imply negative absolute effects. Report the four cells. Use a common vote or frozen selector to isolate grouping, then a refitted selector to measure attainable submissions.

**Training assignment by memory assignment.** Put one independent training draw in slot one and another in slots two and three. Compare an equal mixture of DD and MM to an equal mixture of DM and MD. Cross that assignment with shared versus split rows. Define $J_f$ as the mixing gain under split rows minus the mixing gain under shared rows. All four cells now preserve the marginal distribution in every slot. Enumerate ordered pairs of distinct draws. Record the exact per-slot output IDs, weights and token lengths, and assert equality before joining labels. Memory access cost or cache utilization can still differ.

**Theory opportunity.** Extend [the existing overlap identity](notes/445_overlap.md). For each fixed row assignment let $L_v$ and $R_v$ be success for the first call and the remaining block under version $v$. The mixing gain in coverage equals $\tfrac12(L_D-L_M)(R_D-R_M)$. The interaction $J_C$ is the change in this expected product under row reassignment. This gives a concrete question. Can changes in *observable* disagreement after an update predict the change in alignment of these hidden correctness differences? Seek sufficient conditions, counterexamples with the same observable outputs but opposite rewards, and the least exploration needed to identify the sign. Treat the identity as accounting. A theory claim needs a predictive result or a real limit on what can be learned.

## Method

### A falsifiable proposal for joint learning

Use two decisions at different timescales. **At a learning boundary**, choose how to use each group of verified experiences. **During a request**, choose which attempt is worth adding given the current learner. The scientific bet is that a single prediction about the *change* in the utility of an extra attempt can improve both decisions.

**First implementation.** Start with a small menu and a regularized linear model with interactions. Reserve a neural controller for a demonstrated failure of that model. Keep the answer selector fixed during the first tests. We should be able to identify which decision earned a gain.

| State | Permitted change | Observable signals before choosing | Required control |
|---|---|---|---|
| Weights | One rank-eight adapter trained on verified outputs, directly or with context. Later add one explicitly complementary adapter. | Out-of-fold success on earlier requests, likelihood change on past accepted targets, skill recurrence, cost of training. | All-success replay at matched steps and one adapter trained on a mixture of the same inputs. |
| Memory | Store a trace, extract a procedural card with applicability conditions, store a contrasting pair, or make no new write. | Frequency, retrieval collisions, lexical and structural distance, agreement with previously committed solutions. | Nearest examples, random matched examples, recency, and a fixed-size store of procedural cards. |
| Harness | Select a retry, change demonstrations, use a second adapter, request an explicit counterexample or compile a validated check into the next procedure. | Executability, first-answer structure, disagreement on a fixed prior probe panel, edit and inference costs. | Frozen prompt ensemble, simple validity fallback, confidence-based stopping, a learned router with no update information. |

**Concrete placement experiment.** Split verified history into bundles by skill and source environment. In the diagnostic study clone the same initial state and place a focal bundle in none, one, two or all three components. This is a $2^3$ factorial. A weight write adds the verified target to practice. A memory write makes the experience retrievable. A harness write adds an extracted condition and check to a bounded procedure language. Derive every artifact from the same allowed trace. Use unrelated matched practice and storage to hold capacity and training exposure fixed, plus a second comparison that charges actual extra cost. If a placement is infeasible for a trace, establish eligibility before assignment.

For each branch, evaluate the same subsequent requests with no intervening learning. Compare near repeats, paraphrases, changed entities, unseen compositions and cases in which the earlier technique would now be wrong. Estimate the value of a write to W with M off and on, then with H off and on. A three-way contrast is secondary. A true placement crossover requires different winners on two prespecified types of future tasks with a supported difference in their contrasts. A subadditive interaction alone can come from a ceiling. Include a matched independent-improvement calculation and difficulty-stratified comparisons.

**Efficient scale-up.** The eight branches per bundle are a small laboratory experiment. Share identical weight states when only memory or the harness changes. For the longer study, randomize *whole update batches* between two feasible allocations across paired branches. Shared parameters allow one example to affect every future task. Treat a branch or stream as the intervention unit. Use occasional randomized bundle swaps inside a fixed allocation to measure spillover on unrelated skills. Do not count bundles in a common trained model as independent treatments.

### Learning a decision from one verdict

Let $h$ be the observable history at a common decision point. Initially decide after one standardized draft. An action $a$ specifies the entire continuation including the selector and stopping point. The first action set is stop, resample with the same examples, or try disjoint examples. Add a changed adapter or check only after the first test. Predict the incremental **submitted** utility relative to stopping

$$
g(h,a)=\mathbb E[Y(a)-Y(\mathrm{stop})\mid h]
-\lambda\,\mathbb E[c(a)-c(\mathrm{stop})\mid h].
$$

Set the cost multiplier on calibration streams to meet a fixed average budget. Track a hard per-task cap. Optimize the actual budgeted success endpoint separately from the surrogate. Only use features available before assignment. If the controller wants a second draft to measure disagreement, pay for it and make the subsequent decision from that later point.

* In pilot blocks, randomize once among the eligible continuations with logged probabilities $p(a\mid h)$. Start with a uniform feasibility pilot, then a mixture of the incumbent and uniform exploration. Use no more than three choices initially. Estimate the required exploration fraction from observed arm counts and effective sample size. Include every pilot in service.
* For fixed eligible actions fit a reward predictor $m$ on earlier blocks. For a new logged decision $(h,A,Y)$ form $\widehat r_a=m(h,a)+\mathbf1\{A=a\}(Y-m(h,a))/p(a\mid h)$. Subtract the analogous score for stopping and the measured or estimated cost difference. Only compare actions with support. Preserve unclipped estimates, report weight tails and clipping sensitivity. With binary rewards this score estimates conditional means under randomized assignment, consistency and an eligible action set fixed before assignment. It cannot identify the correct untried answer for a particular case.
* Fit the simplest predictor of these differences using request and agent state. Include an update-sensitive feature such as the change in agreement across disjoint memories on past, unlabeled probes after the last weight update. Compare with an otherwise identical model seeing only present confidence, request difficulty and elapsed block. An out-of-time test must predict which continuation wins before new labels arrive.
* At a learning boundary, propose two affordable write allocations. Use the placement study and past randomized branches to predict each allocation's effect on future submitted utility and on the value of continuing. Rank candidates subject to the training and storage budget. Compare the learned choice to every predefined heuristic. The one-step reward estimator does not estimate the long-run value of a weight update. Evaluate long-run effects in independent forward runs.
* In interactive deployment, a continuation describes a whole policy from a shared observed state. Run only the assigned continuation. A later sequential decision experiment requires new logging and sequential estimators. No free parallel environment histories.

**A concrete first allocation rule.** On development streams use the paired placement clones to set up the features and test for headroom. In the feedback-limited method, fit only on prior randomized, one-verdict branches. For a bundle and proposed write pattern, estimate the change in next-block submitted success relative to filling the same budget with the incumbent rule. Start with a ridge regression on observed recurrence, past success, estimated value of the next attempt under the current agent, disagreement change on past probes, three write indicators and pairwise interactions. Use out-of-time fits, inverse assignment weights where probabilities vary, and whole-batch outcomes for batch interventions. Unobserved next-block skill frequencies are forecast from past blocks. The diagnostic clone labels stay outside training.

For the first prospective comparison fix the rest of the archive and randomize one focal bundle per branch between the incumbent and a feasible alternative. Later generate a shortlist by replacing one incumbent allocation at a time, scoring its predicted improvement net of measured cost and retaining feasible positive changes in descending order. Recompute the budget after each swap. Treat the sum of predicted bundle gains as a heuristic. Measure the discrepancy from realized batch gains to detect interference. Compare to random swaps, recurrence alone, the same rule with the estimated continuation value removed and the same rule with recent update features shuffled. If there are too few branch observations, use a prespecified fixed placement and restrict claims to adaptive search.

### What the complete learner must actually do

~~~text
Start each run with identical initial weights, archive, procedure and budget.
For each block in the fixed stream order
    Freeze the learner and the admissible procedures for this block.
    For each request, generate the common prefix and record eligible actions.
    Assign one continuation, commit one answer or trajectory, record verdict and cost.
    Release the allowed history after the block closes.
    Train the continuation model on chronological records with logged propensities.
    Bundle new successful traces. Propose two feasible ways to distribute practice,
        retrieval entries and reusable checks using only the released history.
    Choose or randomize an allocation. Save its probability and expected gain.
    Apply writes, record the exact procedure change and measure probe shifts.
    Predict next-block utility and freeze the new version before receiving new labels.
Evaluate frozen forward-transfer probes in a separate process with no feedback.
~~~

Implement the search decision first, the placement rule second, then both together. Cross fixed versus adaptive placement with fixed versus adaptive search under the same costs. If the combined learner wins, inspect whether its choices actually depend on recent changes. If only one component matters, claim that component. A useful decision rule can emerge even if a third-order interaction is zero.

### What would warrant the term self-evolution?

Distinguish selecting a fixed procedure, proposing a new procedure, and improving the procedure that proposes future changes. For the middle level, let the model inspect redacted failures and successes, produce a structured edit with an applicability predicate, a check and a fallback, then compile it against a finite set of safe operations. Example operations include testing whether a proposed filter reflects a negation, asking for the missing prerequisite, and trying a contrasting retrieval key. Reject edits with inaccessible fields, hidden labels, arbitrary execution or unbounded retries. Charge proposal, validation and unsuccessful edit costs.

For the strongest claim, carry the edited proposer or its learned update rule into the next cycle. At fixed agent state, compare proposals from the initial and revised editors on the **same new failures**. Independently evaluate the resulting agents on a subsequent block. Include a frozen proposer with the same history, a larger search budget, a random valid edit and replay of all previous edits. Require evidence that later editors produce better future changes across at least two successive cycles. If only the actor improves, describe continual adaptation.

## Campaign

Each wave has a primary question, a cheap diagnostic and a decision. Test one mechanism at a time and use the pilot to choose a small confirmation matrix. Run preparation for independent tasks in parallel with the exploratory work.

### Wave 0 — Audit and instrumentation

| ID | Protocol | Exit condition |
|---|---|---|
| 0A | Reproduce [439](src/pool439.py), [458](src/cross458.py), [459](src/factor459.py) from copied or read-only inputs into a fresh output directory. Recheck row IDs, fingerprints, margins and the D/M training examples. | Exact agreement for deterministic results and documented numerical tolerances for fitted quantities. Keep the [retrieval tie audit](src/ties457.py). |
| 0B | Hash prompt templates, adapters, datasets, action orders, example IDs, decoding streams, terminal criteria and code versions. Build a ledger of every prior use of each split. | No reserved labels in generation, selection, retrieval, edit proposals, prompts, controller features or tuning. |
| 0C | Create unit cases with all calls identical, disjoint successes, all invalid, tied answers, different programs with the same denotation, invalid first answer and a correct answer rejected by selection. | Check the accounting identity, invariance under row relabeling, exact slot marginals, sign reversal when swapping treatments, and no spurious effect on identical cells. |
| 0D | Verify replay of simulated tool and household states, including invalid actions, failed termination, timeouts and budget exhaustion. | Record reset success, action and observation hashes, and determinism under a pinned seed. Drop counterfactual coverage where resets are unreliable. |

### Wave 1 — Falsify the mechanism

**1A. Reproduce the effect without relying on invalid answers.** On known development data use the 7B direct and example-conditioned adapters with a common frozen vote. Compare ordinary decoding with grammar-constrained generation and schema-aware constraints where feasible. Keep all requests in the denominator. Separate syntax, schema, type, runtime, timeout, empty-result and meaning errors. Empty output can be correct. Forbid evaluator-guided fixes. If validity enforcement changes answer distributions, rematch slot marginals **within** each decoder and compare interactions across decoders. A retrospective all-valid subset alone cannot establish this result.

**1B. Separate memory content from prompt variation.** Use the same three-by-three design. Build rows from related examples, random solved examples, lexically matched but semantically unrelated examples, paraphrases of identical demonstrations, format-only scaffolding and a repeated identical prompt. Match lengths, positions and database exclusions, and vary demonstration order separately. Use syntactically plausible decoys only in isolated diagnostics. Compare a true diverse set with content-preserving paraphrases as the leading specificity test. Log actual retrieval overlap and semantic distance. If unrelated material does equally well, examine prompt sensitivity and withhold the skill-specific claim.

**1C. Isolate decoding effects.** Start with greedy plus two temperature 0.7 samples. For the paired sensitivity run, assign each request, draw and stochastic column its own random stream. Reuse that stream across rows and training conditions, indexing by token position so different sequence lengths cannot shift another call. For the independent replication assign separate streams to each cell, with a fresh seed grid. The primary regrouping always reuses one stored grid for both assignments. Include identical decoding repeated on an identical prompt as a negative control. Explore $k=1,2,3,5,8$ using nested prefixes when legal. Compare repeated sampling, all greedy, disjoint demonstration sets and a dependence-aware sampler. A shared prefix must entail the same compute and access to information for every policy.

**1D. Isolate training effects.** Hold target sequences, order, initialization and update count fixed. Compare D, M, random solved context, length-matched context, and one adapter with mixed direct and retrieved training. Run a separate equal-training-token comparison. Sweep context-conditioned fractions 0, 0.25, 0.5, 0.75 and 1 on a small model, then test endpoints and one development-selected interior value at 7B. Include independent adapter seeds and a shared base without a weight update. Inspect whether gradient steps, a change in input distribution or a dependence on retrieved signals best predicts the effect.

**1E. Make the semantic test decisive.** Build a development set of 120 source instructions across quantifiers, negation, temporal constraints, aggregation granularity, entity binding and conditional exceptions. For each, write a meaning-preserving paraphrase and a minimal meaning-changing contrast. This gives 360 instructions grouped into 120 families. Verify that at least one database instance or tool state separates the correct outcomes of the contrast pair. Test invariance to paraphrase and sensitivity to the contrast. Keep source families together. Use a separately authored set for confirmation.

**1F. Trace a loss and reverse it.** Locate tasks where a previously successful attempt disappears after an update. Predefine a sample including gains, losses and unchanged cases. Swap only the adapter, then only the memory row, then the procedure. Insert a valid contrasting example targeting the suspected wrong interpretation versus an unrelated example of equal length. Predict which change restores correct behavior on unseen analogues. A rescue chosen using the gold answer is a diagnostic ceiling. Repeat with an automatically chosen contrast before claiming deployability.

**Decision 1.** Continue the semantic story when the effect persists under a validity intervention, coincides with repeated wrong meanings, and a matched semantic intervention changes it on new instructions. If only formatting changes, investigate validity-aware training as a narrower engineering problem. If prompt variation suffices, keep the search-allocation hypothesis and drop the memory-specific mechanism.

### Wave 2 — Where does a skill belong?

| ID | Experiment | Discriminating outcome |
|---|---|---|
| 2A | Place the same successful bundle in the eight write combinations described above. Pilot 12 bundles across at least four operators, with two training draws, on familiar data. | A placement effect changes with another active component and survives a matched replacement control. |
| 2B | Vary recurrence, breadth of use, ease of verbalizing a rule and exposure to exceptions. Build streams rich in repeated instances, then streams rich in novel compositions. | A pre-update prediction of which skill benefits from practice, retrieval or a check transfers beyond the training operator. |
| 2C | Hold memory count fixed while using exact traces, abstract procedures or matched contrast pairs. Cross with direct versus context-conditioned practice. | Determine whether a memory stores an exception, teaches a general rule or simply perturbs the prompt. |
| 2D | Measure after each of 0, 1, 2 and 4 exposures. At a common checkpoint assign the same new bundle to different components. Include spent-cost curves. | Estimate when another write becomes redundant, beneficial or harmful. Check that a saturation ceiling cannot explain the direction. |
| 2E | After each update evaluate all eight old/new combinations of W, M and H on identical next-block probes. Compare with the complete on-policy run. | Identify immediate component effects versus changes in the data collected by the agent. Incompatible combinations count as failures with explicit reasons. |

The small placement pilot is a mechanism study. Power the confirmation on independent environments and streams. The high-value test is a **forecast** of the best use of a new bundle, made before the affected requests arrive.

### Wave 3 — Predict the next useful attempt

**3A. Establish room for a method.** Use fully graded development panels to compute a reference and two ceilings. First, the best fixed procedure chosen in advance on calibration data. Second, the retrospective best procedure per block. Third, the retrospective best procedure per request. Estimate cross-fitted performance of a feasible router between them. The retrospective choices use future labels and are optimistic. If the best block-specific choice adds little and request features predict nothing beyond confidence, stop scaling the router.

**3B. Predict forward.** Fit successive models given (i) length and complexity, (ii) current confidence and validity, (iii) current retrieval and disagreement, then (iv) the change in these signals after learning. Evaluate signed treatment-effect forecasts on the next block with randomized continuation data. Report value of the induced rule, calibration by predicted-gain bucket, positive versus negative decisions and regret to the fixed policy. Include permuted update histories, a block-index-only baseline, and a leave-one-domain-out transfer forecast. Assess predictions at the same decision point.

**3C. Run the controller on its own history.** Start with the three-action menu. Add an independently trained adapter, then a targeted check as separate extensions. Compare a single controller trained across streams with a fresh per-stream controller. Include the cold start, transfers and exploration failures. Inspect whether decisions change in exactly the skill families affected by a write.

**3D. Test the one-verdict constraint.** Use full development labels to simulate the logged design, exposing only the assigned outcome to the learner. Verify estimator calibration against fully observed procedure effects. Compare a small exploration fraction, uniform assignment and an independent calibration holdout. Evaluate effective sample sizes and service cost. A fully supervised learner is a ceiling with additional supervision.

### Wave 4 — Continual adaptation across skills and environments

Use **six sequential blocks** as the reference timeline. Target 400 learning requests per block where the corpus permits. Test shorter horizons in pilots. For smaller interactive environments define blocks by independent scenario clusters and power on available clusters. Allocate the same starting archive to every agent or start every agent empty. Mark the choice in the run manifest.

| Block | Exposure | Question asked before updating |
|---|---|---|
| 1 | New basic operations, shared initialization | What does the agent solve at cold start? |
| 2 | Same operations, new entities and schemas | Which skills transfer beyond surface forms? |
| 3 | New combinations of previously separated operations | Can the agent compose what it learned? |
| 4 | A shift in vocabulary, interface or tool representation | Does it still apply the right decision under new wording or affordances? |
| 5 | Exceptions to frequent earlier patterns | Does the agent know when another attempt is needed? |
| 6 | New domain with overlapping and unseen operations | Does prior learning improve first-contact performance under shift? |

Build at least three schedules from a common pool. Use skill-blocked order, interleaving and a counterbalanced order that changes which skills arrive first. Match total exposure, task difficulty and feedback volume where possible. Separate the effect of time from content by reversing or rotating skill order. Reserve a genuinely new final domain for transfer. Where acquisition order cannot be justified as historical, describe it as an experimental stream.

Run three linked comparisons.

1. **Common history.** Give each version the same prior approvals and public observations. Swap one component at a time. This measures mechanisms under controlled opportunities.
2. **Independent histories.** Every agent collects its own approvals and writes its own state. Pair the exogenous request order and environment seeds, then let trajectories diverge. This measures what a deployed learner earns. Never fill gaps in one method's archive with another's successes.
3. **History exchange.** At selected boundaries, give identical freshly initialized learners the histories collected by two different agents under equal interaction budgets. Compare transfer after training. This separates an agent that learns better from an agent that collects better teaching examples.

Measure success from the first request, next-block success before any new feedback, cumulative correct submissions, first-contact performance on a newly introduced skill, cost to attain a fixed proficiency, and success on novel compositions. Keep an evaluation-only probe set at each boundary. When reusing a probe for trajectories, release outcomes only after the full run closes. A probe used by the controller must come from a distinct, allowed pool.

### Wave 5 — Actual harness evolution

| ID | Intervention | Test against a simpler explanation |
|---|---|---|
| 5A | Allow the agent to synthesize a new retrieval condition, verification check or bounded repair from released experience. | Select from a static menu of comparable size, with equal validation calls. |
| 5B | Cross frozen or changing weights with frozen or changing memory and frozen or evolving procedure at selected boundaries. | Compare to isolated edits, a matched random edit and an additional independent attempt. |
| 5C | Apply edits learned in one domain to another with renamed APIs or different schemas. Hold out a procedure composition. | Include a textual rule with no executable effect, and an executable check with its explanation removed. |
| 5D | Improve the editor and return it to a common starting actor and common history. | Evaluate crossover between old and new editors, matched proposal counts, matched tokens and two successive rounds. |

Track each edit's ancestry, trigger frequency, incremental wins and losses, cost and persistence of benefit when base weights change. A growing library that is never called is evidence against the story. Repeat the comparison with the best edit deleted in an offline ablation to detect dependence on one lucky discovery.

### Wave 6 — Generalization and confirmation

Start external task preparation during Wave 1. Lock one primary mechanism and one primary method comparison after the pilot, then produce an untouched confirmation report. Develop the method on a separate development stream if the mechanism confirmation comes earlier. No confirmation case becomes a tuning example for a claim on the same cases.

| Setting | Role and split | Outcome and controls |
|---|---|---|
| Spider internal development | Familiar data for debugging, mechanism discovery and cost estimation | Local execution, test-suite agreement, explicit language contrasts. Keep official validation reserved pending the split audit. |
| [BIRD](https://arxiv.org/abs/2305.03111) or an independently sourced SQL corpus | New schemas for replication. Separate source training databases, calibration databases and sealed transfer databases before fitting. | Execution across database instances when feasible. Control for domain evidence, value lookup and schema exposure. No application-specific tuning on the transfer portion. |
| [TaskBench development](notes/420_graph_pre.md) | Fast transfer of the matched call matrix to structured plans | Compare the known tool-count condition with an unknown-count menu. Control distractors, tool ordering and equivalent valid plans. Exact graph matching alone cannot support an execution claim. |
| [ALFWorld](notes/435_native_pre.md) | Local interactive pilot with persistent state changes. Partition by room and task family. | Episode success under ten primitive commands, commands spent, object-density heuristic, scripted versus learned decisions. Keep official validation separate. |
| [τ-bench](https://arxiv.org/abs/2406.12045) or an equivalent executable policy environment | External interactive confirmation, subject to compatible local execution and sufficient independent scenarios. Group variants by underlying goal. | Terminal state, compliance with stated constraints, normal tool observations, latency and simulator variance. Hold simulator version fixed and repeat a subset with another simulator. |
| Independent language challenge | Author a sealed set of intent-preserving and intent-changing pairs after pilot taxonomy lock, drawn from new schemas and goals. | Accuracy on both members, error concentration, transfer of the automatically chosen correction and blinded adjudication. |

**Substitution plan.** If an external benchmark cannot be mounted or runs at floor, document the failure before using a substitute. Use a local transactional simulator with checked state changes and human-authored policies for development, retaining another real execution setting for any broad agent claim. On a tool environment the three attempts may be alternative proposed *next actions* from one state. Execute only the chosen action. Comparing three complete rollouts with saved resets belongs to an explicitly priced offline study.

**Models.** OLMo-2 Instruct 1B for iteration, 7B for the reference replication and 13B for a scale check. These are one family. Check the cached SmolLM2 checkpoint for a cheap cross-family pilot. Plan a competitive, permitted independent family in the 7–12B range, for example a compatible Gemma or Llama instruction checkpoint if available under the environment's terms. Pin revision, tokenizer, chat template and numerical precision. Report which models were actually run. Match data and deployment budgets, allow equal calibration opportunities for native templates, and report floor or ceiling behavior. Do not classify different LoRAs as different foundation models.

### Exploratory branches with bounded commitments

Run one discriminating experiment per branch on development data. Promote at most two into the confirmation design. Record all outcomes, including the experiments that stop.

| Branch | Cheap probe | Promote when |
|---|---|---|
| Decision boundaries in language | Pair a general rule with a rare exception versus adding a second typical example. | The exception selectively restores the contrasting interpretation on unseen instances. |
| Memory as counterevidence | Retrieve an example with a similar surface form but a different operator after the first draft. | It beats both nearest and random retrieval at equal tokens and changes the intended operation. |
| Internalization over time | Hold retrieval fixed and compare the effect of one more example as a skill moves into weights. | Its marginal value changes predictably with exposure across disjoint skill groups. |
| Data collection as a learning objective | Exchange equally costly histories from agents that explore broadly versus exploit. | Later learners trained from exploratory histories earn enough to compensate for the collector's early losses. |
| Genuine algorithmic novelty | Compare a new bounded edit with the closest human-written procedure and extra independent sampling. | Its action trace differs in a meaningful way and the effect transfers to a fresh family. |
| Expressive versus semantic variation | Change wording, identifier names and demonstration order while preserving semantics. | A semantic measure predicts service after conditioning on validity and lexical differences. |
| Break-even horizon | Run short, medium and long exposure schedules, charging training and edit search. | A stable, interpretable switch in the preferred strategy occurs as recurrence changes. |
| Robustness of the evaluator | Perturb database contents, tool aliases and decoy ordering while preserving the question's intended goal. | The effect generalizes under a stronger outcome check, or the evaluator uncovers a systematic benchmark artifact. |

## Evaluation

### A compact matrix of comparisons

| Comparator | What it rules out | Where required |
|---|---|---|
| Frozen agent, single call and best fixed three-call procedure | Gains from the original model or simply spending more calls | Every domain |
| Direct, context-trained and mixed single adapter with all successes | More practice, training length, and averaging the two inputs | Every weight study |
| Shared retrieval, disjoint greedy retrieval, independent sampling, random matched demonstrations | Extra prompt variation or a weak retrieval policy | Every search study |
| Two independent same-recipe adapters, stratified population and a dependence-aware sampler | Ordinary ensemble variance and existing diversity methods | SQL and one further candidate-generation domain |
| Memory only, weights only, harness only, each pair and all three | Does every update channel contribute under a common opportunity? | Placement pilot and selected full checkpoints |
| Alternating training and harness revision, experience-conditioned learning | Existing co-evolution strategies | Main method comparison |
| Confidence stopping, validity fallback, static router, adaptive router without update features | Cheap substitutes for joint adaptation | Main method comparison |
| Density heuristic, scripted workflow or domain-specific validator | An inexpensive non-neural policy may win | Interactive tasks |
| All candidates graded, perfect selector, retrospective best policy | Distinguish selection limitations from missing proposals and insufficient room to improve | Offline analysis only |

Use released implementations where compatible. If authors' implementations require stronger feedback, different models or remote services, report a faithful reproduction in its own regime and a clearly labeled matched adaptation. Keep the same feedback budget for the primary table. Give competing methods the same access to calibration data, training search and observations. Choose the primary fixed and adaptive competitors on calibration using an explicit tie rule of lower total cost, then freeze them. Show all strong alternatives on the test and disclose any that beat the chosen comparator.

### Distinguishing semantic and surface variation

Use [distilled SQL test suites](https://aclanthology.org/2020.emnlp-main.29/) where supported. Group outputs by execution signatures over multiple instances and by observed action effects. Treat a shared signature as evidence of equivalence subject to the strength of the tests. Compare to canonicalized syntax trees, plan edges, lexical overlap and embedding distance. Program text alone cannot determine a language interpretation.

For $k\ge2$ define $E_k$ as the fraction of all unordered slot pairs that are both executable, both wrong and assigned the same specific semantic error. Give nonqualifying pairs zero contribution. Show the numerator alongside the prevalence of executable wrong pairs and the conditional fraction among them. Cases labeled ambiguous or unclassifiable get separate counts and sensitivity bounds. If the total fraction declines because accuracy rises but the conditional fraction rises, report both directions. For a claim that training concentrates errors, require evidence beyond a shift in how often answers are wrong.

* Predefine an error taxonomy covering wrong entity or argument, scope or quantifier, missing negation, time, aggregation or ordering, dependency or precondition, and exception handling. Code validity and tool failures separately. Allow equivalent correct alternatives.
* Have two annotators, blind to model and treatment, independently label a stratified development sample. Include unchanged successes and losses. Pilot 50 families, revise the rubric once, then freeze it and double-code the confirmatory sample. Adjudicate conflicts, report raw agreement, a chance-corrected measure and the unresolved fraction.
* For stratified annotation record inclusion probabilities and weight back to the declared population. As a planning target start with 300 independent source families for confirmation and size using pilot variance. Assign all alternative outputs for a source family to the same evaluation partition. If expert review is unavailable, publish a narrower execution-based claim.
* Require the mechanism to predict both an error and a specific correction. Choose the correction from admissible observations before seeing the target verdict. Compare with another correction matched on cost and wording. Inspect side effects on requests that were originally solved.

### Endpoints and analysis contract

Choose the lead claim before confirmation. Use the following as defaults. Resolve any changes on development and date them.

| Claim | Primary measure | Minimum evidence for the stated claim |
|---|---|---|
| The value of varied memories changes after training | $I_C$ at three calls under the strongest shared validity constraint, averaged within source requests | A negative paired interaction on fresh tasks. Report all cells, $I_S$, and the independent $J_C$ replication even if inconclusive. |
| Attempts converge on an incorrect meaning | Contrast in $E_3$ after demonstration versus direct training with split examples, plus an independently scored contrast-pair intervention | More repeated semantic errors with comparable opportunity to err, and targeted relief on new examples. Wrong semantics must be distinguishable from invalid outputs. |
| The agent can forecast the value of a write | Success difference on the next block between the precommitted predicted placement and the calibration-selected fixed allocation | Useful forecasts under novel combinations and held-out environments, with all write costs included. |
| Joint adaptation improves service | Paired difference in cumulative correct submissions divided by all arriving requests at matched end-to-end budget | Beat the fixed and adaptive comparators. Include pilots, cold start, failed edits and budget exhaustion. Report separate first-contact forward transfer. |
| The editor improves | Improvement obtained by changing only the editor on a common actor and new history | Repeated gains under equal search budget on fresh environments. |

**Primary population.** Give equal weight to prespecified task domains, then equal weight to independent stream replicates within a domain. Within a stream weight requests equally. For the controlled SQL replication use a request-weighted contrast with database-level clustering, and show the equal-database result. Keep the interactive and panel estimates separate if they measure different interventions. Report absolute rates, percentage-point differences, uncertainty, numerical denominators, failure counts, per-domain results and the distribution over runs.

**Uncertainty.** Pair methods on exogenous stream order and environment draws. For a fixed collection of models, average over exact assignment permutations within a request and resample independent database, source-meaning or scenario clusters. For learning claims, include independently trained trajectories. When the same tasks appear under several seeds, use crossed task-cluster and run resampling or a crossed model, with a sensitivity holding each axis fixed. Show leave-one-domain-out and leave-one-seed-out results. A thousand simulator reruns of one goal remain one goal for task generalization. Report all paired contrasts with 95% intervals. For small numbers of clusters use a design-respecting randomization comparison where assigned and publish raw cluster differences. Avoid a task-level significance claim from seed averages alone.

**Power and multiplicity.** Begin with three paired training and stream draws for development variance, then target at least five independent training histories per main cell for confirmation, increasing when precision requires. Use a disjoint pilot to simulate the intended analysis under a zero effect, the minimum useful effect and variation in density of invalid outputs. Preserve cluster sizes, run variation and paired correlations. Select enough clusters and histories for 90% power at the planned level where feasible. As a rough check, independent paired binary observations with discordance 0.15 and a 0.02 effect need about 3,940 pairs at two-sided 5% and 90% power before clustering. Size the actual interaction tests by simulation. If available data are inadequate, publish the detectable effect and interval.

Prespecify one primary endpoint and budget per lead experiment. For a compound claim require the mechanism and method tests to pass in sequence. For alternative confirmatory comparisons in one family use Holm adjustment. Additional models, subgroups, seed searches, alternative metrics, interventions chosen after grades and new thresholds are exploratory. Stop for implementation failures or a prespecified development gate. Do not stop a confirmatory run at a favorable interim result.

**Practical bar.** For a large methods paper target a point estimate of at least +2 percentage points over the strongest affordable comparator at the declared budget, with uncertainty excluding zero, on the aggregate and positive direction in both main settings. Report whether the lower bound itself clears two points. A separate efficiency claim can target ≥20% savings at matched quality with a predeclared noninferiority margin of 0.5 points and a paired cost interval. Choose the claim and a cost unit before confirmation. Require independent evidence in two task types and two model families for a broad generalization claim. Narrow the claim to the settings supported if this fails. These are internal decision thresholds.

### Resource accounting and negative results

* **Matched calls** isolate grouping. **Matched tokens** test how much context buys. **Matched total cost** tests whether deploying a continual learner pays for itself. Present all three. The primary method comparison uses total cost at a prespecified stream length.
* Measure training and serving GPU-seconds by hardware, input and output tokens, failed jobs, edit generation, validation, retrieval CPU time, memory size, tool or simulator calls, execution checks, peak memory and median and tail latency. Separate one-time preparation, common research-only full-panel grading and deployment costs. A strategy that inspects all nine outputs in production pays for nine.
* Compare on a common hardware class or use measured matched-workload conversion, showing raw per-device totals. Include preprocessing and any human labeling required by a method. State whether the bottleneck is training, inference, actions or latency. Plot break-even horizons. A budget overrun triggers the prespecified cheap fallback, then unanswered requests count as failures. No truncation of denominators.
* Audit format errors, semantic error, no eligible proposal, wrong vote, correct discarded proposal, missing skill, execution failure, timeouts, refusal of useful edits and harmful accepted edits. Publish both net changes and paired wins and losses. Log unavailable resources separately from scientific nulls. Keep every prespecified seed in the disposition table.

## Operations

### Sequencing and compute

Work in parallel where the scientific dependencies permit. These are indicative allocations for planning, with release of each later wave conditional on the preceding result. Check available resources separately before scheduling.

| Work package | Can run alongside | Proposed starting envelope | Decision before expanding |
|---|---|---:|---|
| Reproduction, split audit, annotation pilot, tool replay | All preparation | CPU plus up to 2 GPU-hours for smoke tests | Reproduce known results and deterministic fixtures |
| Validity and content challenge | External data setup and baseline ports | 8–20 GPU-hours | Effect persists or an alternative actionable mechanism emerges |
| Placement clones and forecasts | Interactive pilot | 15–40 GPU-hours | Placement rankings differ predictably and estimates have adequate support |
| Continual learners and serious comparators | Finalize independent annotations | 30–80 GPU-hours | End-to-end advantage over simple controls on development |
| Sealed replication across families and domains | Prepare reproducibility package | Re-estimate after pilot throughput and power analysis | Freeze methods, support, seeds, comparators and outcomes |
| Editor evolution extension | After an effective procedure library exists | Separate estimate after a two-edit pilot | New edits improve over a fixed proposer per unit cost |

**Calibration.** From the [allocation ledger](results/cl/allocations.csv), the six 7B H200 jobs running [call439](src/call439.py) used 11,892 GPU-seconds or 3.30 GPU-hours for 128,640 incremental sampled candidates. Six 1B H100 jobs used 7,710 seconds or 2.14 hours for the same count. The nine 7B H200 [448 jobs](src/train448.py) used 18,131 seconds or 5.04 hours across training, controls and generation. These are different workloads. Study 439 reused cached greedy cells and adapters. New constrained decoding, longer contexts and simulators require timing pilots.

For each new cell count unique generations as requests × versions × distinct inputs × decoding columns × draws, removing only verified cache hits. Multiply by measured seconds per candidate for that model, batch, constraint and context length. Add measured training, data staging, simulation and rerun allowance separately. Estimate probability of completing a shard within its time limit using the slow tail of pilot measurements. Recompute the campaign estimate after every wave.

**ICE execution plan.** If the existing allocation and launch configuration remain applicable, use up to four H200 lanes for 7B, larger adapters and reference checks, and up to four H100 lanes for small-model controls, alternative implementations and simulator inference. Any available device can take compatible work. Balance comparison arms across devices. CPU workers handle execution, verification and aggregation. Warm a small shard before expanding. Shard by independent seed, treatment and disjoint request range with stable IDs. Pin the paired seed map and randomization separately from job numbers.

The local [launcher](jobs/cl_launch.py) and [usage accounting](src/cl_usage.py) encode a particular planning window described in [456](notes/456_resume.md). Check the active allocation, timetable, job caps, memory and runtime before launch. Do not interpret dates in an old plan as a new reservation. Use success dependencies for required artifacts. Failed upstream checks block dependent grading. Do not respawn identical failures. Record the cause, ungraded changes and the targeted retry. Hardware availability changes throughput, never the eligibility of a trial.

### Reproducibility contract

Create one dated plan and immutable input manifest per wave. Use new study IDs and output paths. Preserve existing results and the historical draft. The following paths are proposed for implementation under the research directory.

~~~text
notes/<study>_pre.md                hypotheses, exclusions, gates, cost accounting
results/program/<study>/inputs.json  version hashes, release time, block and seed map
runs/<study>_<arm>_<seed>_<job>/     arguments, model state, edits, cost and public traces
results/program/<study>/choices/     signed-off action and forecast records before grading
results/program/<study>/grades/      separately produced evaluation data
results/program/<study>/report/      paired effects, uncertainty, manifest and failure table
notes/<study>_results.md             interpretation, changes, nulls and next decision
~~~

**Minimum row fields.** Record stream, block, family, source environment, request, task order, model revision, adapter and memory hashes, harness and parent ID, retrieval candidate and selected IDs, exact tie resolution, prompt and decode IDs, sampling seed, feasible actions, assigned action and probability, predicted value, committed action, observations, release time, verdict and disaggregated costs. The private grader keeps references and counterfactual outcomes elsewhere. For interactions record simulator state and command history. For edits record the proposal, validation attempts, decision, lineage and downstream trigger count.

**Separation checks.** No future request verdict, hidden tool state, alternate trajectory grade, reference query, privileged skill label or later checkpoint can enter the learner. Use as-of-time indexes for the archive, exclude duplicate and near-duplicate source families across splits, and explicitly label access to future unlabeled inputs if any transductive variant is tested. The primary online learner gets only present and past inputs. Re-evaluate the [exact retrieval tie issue](notes/448_results.md#reconstruction-and-provenance) before building any new archive. Verify common candidate fingerprints and generation receipts independently. A shared account plus distinct processes is procedural isolation. Do not claim stronger access control.

**Before a confirmation run**, publish internally the frozen hypothesis, treatment code, primary contrast, sample definition, unit of inference, comparison budget, missingness policy, effect threshold, analysis code tested on synthetic outcomes and a hash of the split. Archive a failure ledger and check committed outputs before decoding final grades. Release scripts, processed metadata, redistribution-permitted artifacts and recipes to reconstruct restricted components. Redact identifying environment information and private papers from any public bundle.

## Paper plan

### Lead outline

**Working title** — *What Should an Agent Learn Once? Continual Learning Across Weights, Memory and Search*

**Proposed abstract, written as a research question.** A language agent can train on a successful trajectory, retrieve it later and encode it into a reusable procedure. When does one use make another less valuable? We study how an update changes the contribution of an agent's next attempt. A controlled reassignment of complete model outputs keeps individual calls fixed in distribution while varying how they work together. We pair this design with language contrasts and executable environments to distinguish shared errors of interpretation from failures of validity. We then test whether an agent receiving one terminal outcome per request can predict where a skill will be useful and adapt its procedure as it learns. The central criterion is success across the entire learning stream, including exploration and the cost of updating.

Replace the last two sentences with quantified findings and the strongest failure case only after independent evaluation. If the method fails, write the paper around how to predict and diagnose the phenomenon and state the negative deployment result.

| Section or exhibit | Required evidence | Reader's takeaway |
|---|---|---|
| Opening figure | A real, independently checked request with three different valid programs, their meanings before and after a weight update, and a successful or failed targeted correction | Why a better single call need not improve the agent |
| Problem and design | Timeline of writes, three-by-three assignment diagram, slot invariance checks, one-verdict boundary | Which interventions are identified and what the agent can observe |
| Figure 2 and Table 1 | All cells of $I$ and $J$, individual means, reachable success, selected accuracy and strongest fixed policy | How much is due to grouping versus selection and how far the result travels |
| Mechanism figure | Enforced validity, matched content, repeated semantic errors, a contrastive rescue and an equally priced placebo | Which interpretation changed and which competing explanation survived |
| Placement figure | Marginal value of each write by exposure and skill type, predicted and realized rankings for new bundles | Where a skill should be learned and when it should remain available as an alternative |
| Method and main results | Chronological service curves from the first task, next-block forecasts, equal-cost frontier and external interactive replication | Whether acting on the prediction helps over strong fixed and adaptive baselines |
| Limits and appendix | Per-seed traces, annotation agreement, unsupported actions, failed interventions, below-floor models, alternative selectors, costs and complete split audit | Where the phenomenon stops and what the evidence cannot establish |

**Venue choice.** The [ACL call](https://2027.aclweb.org/calls/main/) highlights homogenization and requires a language-processing contribution for agent work. Lead with semantic interpretation and a rigorous repair experiment for that audience. Target the code and language area if only structured semantic parsing survives. For an ML audience lead with causal placement, identifiable feedback or a resource-constrained learning principle that predicts performance outside language-specific tasks. Preserve F's [existing draft](paper/revision/start.tex) as a separate line. Do not let a deadline turn a development result into a confirmation.

### How to decide which paper to write

| Outcome on fresh data | Action |
|---|---|
| Semantic mechanism survives, allocation improves service and the advantage transfers | Write A+B+C as one paper with a single claim about predicting and using the changing value of the next attempt. |
| Mechanism survives, generic diversity methods tie the learner | Write A+E only if the test predicts an important error in an outside agent or exposes a consequential evaluation failure. Report the tie. |
| Memory specificity fails, placement forecasts work | Lead with B. Identify what type of prior experience transfers. Use generic perturbations as a serious baseline. |
| Training effects are small, the adaptive runtime wins | Lead with C only if update history beats a static or confidence-only controller. Otherwise treat it as a budget optimization result and reassess ambition. |
| New procedures transfer and the revised editor beats the old editor | Advance D with an independent stream and equal editing budgets. Keep the simpler fixed-menu system as its comparator. |
| Only the queue guarantee remains interesting | Move to F with harmful proposals and a risk-matched design. Avoid an ACL language claim unless language processing becomes central. |
| No effect beyond validity or weak controls, no practical gain | Stop expansion. Preserve the data, null analyses and reusable tests. Design the next question from the errors, without reopening the confirmation set. |

### Reviewer stress test

Before drafting, ask a collaborator to reproduce one headline result from the frozen manifest and argue each objection using our released tables.

- Could the result be produced by changing only length, temperature, number of attempts, invalidity or the selector?
- Does the claim still hold when repeated correct responses are distinguished from repeated wrong meanings?
- Did any student receive stronger labels, more practice, more compute or earlier access to the next task?
- Can the forecast be made before seeing the outcome, and is it useful on genuinely new skills?
- Does the best simple agent already reach the same cost–accuracy curve?
- Could the main result be explained by a single database, tool family, simulator seed, editing opportunity or unusually weak baseline?
- Which result would make us retract the strongest sentence in the abstract?

## First batch

The following is the proposed first work order. Reserve fresh evaluation for later. Use a new namespace and leave the previous panels untouched.

| Order | Concrete work | Artifact and decision |
|---|---|---|
| 1 | Record prior exposure by split, verify the 439, 458 and 459 manifests, then independently recompute one paired table from the raw development cases. Test the equal-marginal assertion on deliberately broken inputs. | A pass/fail report and a clean evaluation harness. Any mismatch blocks new interpretation. |
| 2 | Choose up to 256 familiar development requests by a deterministic, database-stratified draw independent of outcomes. Freeze IDs and counts. Profile 32 of them on both hardware types. | Time and memory per generation, constraint support, accepted fraction and a costed job manifest. Retain the 32 inside the pilot. |
| 3 | Run D and M at 7B with three paired training draws, two decoders, and three matched content conditions. Use related demonstrations, unrelated length-matched demonstrations and paraphrases of one common set. Make a full nine-cell grid per condition. Use a frozen vote. | At 256 requests this is at most $256\times2\times3\times2\times3\times9=82{,}944$ candidate generations before verified cache reuse. Compute $I_C$, $I_S$, $J_C$, validity, repeated denotations and uncertainty for planning. |
| 4 | In parallel author the first 50 contrast families, verify them on separating states, double-code semantic errors and run a small ALFWorld or local tool reset test. Prepare independent SQL access and a second model. | A taxonomy, disagreement log, replay checks and a list of eligible confirmation sources. |
| 5 | Estimate the room for adaptation using current development outcomes. Compare the best fixed policy, a confidence baseline and a forecast made from earlier blocks. Sketch the eight-branch write intervention for one skill. | A forecast audit and one complete illustrative placement trace, with costs and no hidden labels in features. |
| 6 | Review evidence and choose one lead story, one falsifying alternative and a bounded next batch. | A dated decision memo with full pilot results, estimated power, reserved populations, budget and stop conditions. |

**Immediate decision rule.** A small pilot with a wide interval is inconclusive. Use it to size a new test if the mechanism remains plausible and the required precision is feasible. If constraints eliminate the effect and the remaining semantic error pattern matches placebo variation, do not spend the next batch on a larger identical grid. If the effect survives but even a well-calibrated router has negligible headroom, prioritize the measurement paper. If predictions travel across skills and controller gains pay for their own exploration, release the budget for on-policy continual learning.

### Local map for the next researcher

| Need | Starting material |
|---|---|
| Current review and scope | [Review](ACL_REVIEW.md), [separation](SEPARATION.md), [joint literature](notes/441_joint_literature.md), [adoption literature](notes/425_update_prior.md) |
| Matched panels and inference | [Design](notes/439_shared_memory_pre.md), [generation](src/call439.py), [selectors](src/panel439.py), [scoring](src/grade439.py), [pooling](src/pool439.py), [crossed analysis](src/cross458.py) |
| Continual learning and one verdict | [Three rounds](notes/418_results.md), [student trial](notes/448_inside_pre.md), [decisions](src/decide448.py), [transfer contrasts](src/factor459.py) |
| Other environments | [Workflow design](notes/420_graph_pre.md), [tool code](src/work420.py), [household design](notes/435_native_pre.md), [execution](src/execute437.py) |
| Reproduction and accounting | [Replay audit](src/ties457.py), [CPU wrapper](jobs/torchbig.sh), [GPU wrapper](jobs/run.sh), [launcher](jobs/cl_launch.py), [ledger snapshot](logs/skills_usage131.txt) |

Start with the first batch. The decision we need from it is whether learning changes which **meaningful alternative** the agent should try next, and whether the agent can recognize that change from information it actually has.

