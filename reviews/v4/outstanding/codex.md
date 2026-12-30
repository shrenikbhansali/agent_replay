# Research memo — The next discovery for paper D

## 1. The scientific bet

**Target discovery:** Even when proposals are randomly ordered and every retained answer passes verification, filtering a teacher’s choices for correctness can teach a student a predictable, costly position preference through examples with only *one* acceptable answer—and independently shuffling the proposals after verification can prevent those errors without changing a single demonstrated solution.

This is a hypothesis, not an established interpretation of the existing results. I would pursue it even if it ultimately requires changing the title.

The consequential insight would be that **randomization before selection is not randomization after selection**. A collector can randomize candidate positions, verify every demonstration, and have no discretion about which correct answer to retain on an example, yet still create supervision for an irrelevant feature. The field would have a reason to preserve rejected attempts, audit the joint distribution of presentations and accepted answers, and separate the presentation used for verification from the presentation used for learning.

### What already makes D a clear oral

The factorial reversal is the central achievement. Holding continuation credit fixed, changing the first differing token moves the signed accuracy gap by 73.5–150.9 points. Changing continuation credit at fixed first assignment moves it by at most 15.8. The prospective transfer to unfamiliar proposers is particularly convincing: FIRST produces contrasts of approximately 64 points in both families, versus 0.6 and 2.7 for NEXT.

That is a memorable causal experiment about autoregressive supervision. It deserves a focused paper even without a successful practical intervention.

What would move me to outstanding-paper advocacy is a discovery explaining **when an apparently innocuous collection procedure creates consequential supervision, predicting its effects before observing the student, and successfully intervening on its cause**. I would value this more than another dramatic reversal under constructed credit assignments.

### The strongest surviving skeptical explanation

These writers learn ordinary position-dependent selection followed by copying or execution. The first differing token supplies a particularly coherent optimization signal; the supplied prefix makes most subsequent tokens easy. Neither a special internal commitment mechanism nor a general failure of reasoning is required. Zero assisted successes when neither independent Python proposer passes (Table 24) is especially important here.

The proposed discovery should survive this explanation. Ordinary selection becoming systematically corrupted by verification would itself be important.

### Two competing routes

| Criterion | **A. Verification-induced supervision** | **B. A predictive theory of branching decisions** |
|---|---|---|
| Scientific question | Can correctness filtering create harmful preferences without a choice between correct labels? | Can the structure of competing prefixes predict which solution a trained writer will choose? |
| Decisive evidence | Prospective prediction and prevention of errors in a naturally populated training pipeline | Quantitative predictions of choice reversals under novel prefix structures at fixed solution frequencies |
| Field consequence | Change collection and distillation practice | Change how autoregressive supervision and decoding are understood |
| Main risk | Real effects cancel or simpler selectors dominate | A beautiful construction explains an artificial interface rather than general learning |
| Dependence on natural one-token effects | None for the central discovery | None, but requires genuinely predictive structural evidence |

**Lead: A. Fallback: B.** A has the greater opportunity to discover something practitioners would otherwise systematically miss. B is more experimentally controllable and scientifically independent of whether natural logs contain a substantial positional signal.

For A, consequential natural exposure, causal identification, prediction and an effective intervention are necessary. Localization at one token would make the connection to D extraordinarily satisfying, but exceptional efficacy per unit of update, multi-generation transmission, noncopy reasoning and superiority of token-level repair are **not** necessary propositions. Do not make one discovery contingent on establishing all the others.

## 2. The decisive investigation

### Build a real collection pipeline, not another treatment disguised as one

For each incoming training problem:

1. Obtain two independently generated candidate solutions under a fixed generation budget.
2. Randomize their presentation once. Ask a frozen teacher to select the better solution without access to the hidden verifier.
3. Verify its selection. If successful, store the selected text and original display; otherwise discard the example from student training.
4. Independently grade both candidates offline for scientific analysis. Retain the records of all attempts.

Use ordinary whole-response likelihood, one stored demonstration per accepted problem, no artificially enriched ties, no imposed first/last convention and no requirement that alternative histories both succeed. Preserve duplicate proposals, failures and the natural distribution of problem difficulty.

I would use **APPS training and MATH training for new collections**, with untouched test partitions and independent transfers such as CodeContests and ASDiv, subject to verifying availability, numerical grading compatibility, contamination and prior project exposure. These are proposed datasets, not verified fresh cohorts. Freeze those decisions before collection. Use Qwen and OLMo instruction writers, with independent candidate generators and a teacher chosen for a defensible collection role, not previous positional sensitivity.

This establishes effects in an actual executed academic pipeline, not their prevalence in commercial systems. GenSelect supplies an external observational anchor where its provenance permits one.

### Identify the mechanism before measuring the cure

On an incoming problem with exactly one passing candidate, let \(Z=+1\) if it appears first and \(-1\) otherwise. Let \(A\) indicate acceptance.

The signed exposure contributed by single-success problems is

\[
S_{\rm single}=\frac{1}{N_{\rm incoming}}
\sum_{i:\,\text{one pass}} Z_i A_i.
\]

With randomized order, its expectation is half the sum of the teacher’s first-versus-last acceptance-probability differences over these problems, divided by the incoming population size.

This is the key prediction: **a positional preference in verification can manufacture a positional signal in correctly labeled examples that admit no alternative correct target**.

Estimate the corresponding exposure from ties separately. Run the teacher in both orders on a prespecified diagnostic sample to estimate the directional selection effect. Shadow judgments are for identification, not additional training exposure.

The author-side result of 1,370 changed acceptance decisions in 4,608 attempts makes this promising, but does not establish it. Oppositely directed changes could cancel.

### Run the smallest factorial that distinguishes the explanations

Train on the *same accepted questions and identical selected replies*:

| Training presentation | Single-success rows | Multiple-success rows |
|---|---|---|
| Logged | Original | Original |
| Singles refreshed | Independent | Original |
| Ties refreshed | Original | Independent |
| Fully refreshed | Independent | Independent |

The independent display is drawn after acceptance, not deliberately reversed. Couple initialization, row order, batching, targets and loss normalization. Check that reordering does not invalidate textual cross-references.

The full refresh is the deployable intervention: it requires no extra teacher judgments or alternative grades. The two intermediate arms identify where its effect enters.

Add a matched sham that changes comparable numbers of displays while approximately preserving signed exposure. This distinguishes removing a systematic association from generic reshuffling or regularization.

**My strongest prediction:** in a collection where the measured signed exposure predominantly comes from single-success examples, refreshing those examples will account for the direction and substantial magnitude of the student’s change; refreshing ties alone will not. A collection with negligible signed exposure should not be promised a gain.

### Make a genuinely prospective forecast

Freeze a forecasting rule using development collections only. Use the measured acceptance and tie exposures, together with a frozen writer’s order-symmetrized preference between candidates and its response to order.

Predict, before training the new students:

- The direction and approximate magnitude of the learned order shift.
- Which candidate a logged student will disproportionately adopt relative to a refreshed student.
- Where that change is expected to correct rather than introduce errors.

One feasible implementation is a calibrated candidate-choice model with content margins, position and measured training exposure as predictors, including a category for generating neither candidate. Compare it against equally calibrated models using teacher reliability, solver identity, whole-answer likelihood, raw target-position frequencies and preexisting order effects. Score forecasts of candidate transitions on **all** evaluation problems, not only observed switches.

The earlier four-judge forecast is useful development evidence. Predicting another aggregate interaction on the same tasks is no longer the interesting challenge. The new test is transport to unseen problems and a new collection process.

### Demand a consequence, not just a smaller gap

The primary endpoint should be the paired difference in verified accuracy between fully refreshed and logged students, **per incoming evaluation problem in its original, independently assigned display**:

\[
\Delta=\frac{\#\text{errors corrected}-\#\text{new errors}}
{N_{\rm evaluation}}.
\]

Include zero-, one- and multiple-success lists, malformed responses and timeouts. Never condition on teacher success, student disagreement, exact reproduction or joint solo success. Report corrections and regressions separately, alongside complete-order robustness and absolute accuracy.

Compare with the unadapted writer, unaided solving, a development-selected fixed solver with available visible checks, a competent content-based selector, and uniform whole-passing-reply redraw where all training grades are available. Report additional computational and grading costs.

A positional shortcut can disappear because a model becomes uniformly worse. The separate two-generation experiment already illustrates the danger: the interaction fell from 28.47 to 4.37 points while average accuracy declined slightly. That is not prevention of harm.

Use paired training runs and problem-level uncertainty, respecting shared fits and database clusters where applicable. Determine replication effort from pilot variability and the precision needed to distinguish competing policies. Lock the forecast, collection rule, comparisons and analysis before opening the independent evaluations.

### The especially valuable bridge back to one token

On single-success rows, compute the first distinguishing token of the passing candidate and its failing competitor. Teacher-force the **same passing target** under both original and refreshed displays.

Independently assign the original versus refreshed display to the loss at that token and to all remaining losses. This produces a new factorial experiment without changing the target or pretending there were two valid labels.

If refreshing that one loss reproduces the effect of refreshing the entire presentation, while restoring the original display there restores the preference, D gains a deeper interpretation: the important branching structure may be that of the **available proposals**, not merely the accepted target distribution.

Compare against adjacent and high-loss continuation positions. Document optimizer-update magnitudes and meaningful dose-response ranges. The existing matched-strength failures preclude claiming exceptional efficiency per unit of update; do not repeat a minimum-strength comparison that largely extinguishes the intervention.

**Abandon the lead headline** if the exposure fails to predict the direction of transfer, the single-success intervention does not identify the proposed channel, or refresh merely redistributes errors without credible full-workload benefit. If the collection result succeeds but token localization fails, publish the collection discovery under an appropriate title.

## 3. The fallback discovery

If realistic exposure is weak, pursue a stronger account of conditional supervision rather than manufacture a stronger collector.

Use three accepted solutions with fixed probabilities \(0.40,0.35,0.25\). Give the latter two a shared distinguishing prefix. An ideal greedy conditional learner chooses the 0.35 solution: it first takes the branch with mass 0.60. Regroup the prefixes so that the 0.40 and 0.25 solutions share a branch, and the predicted choice changes.

The experiment is **not** demonstrating this elementary calculation. It is predicting, prospectively, which errors actual writers will make on new conflicts when executable, meaning-preserving representations change the grouping of candidates. Counterbalance lexical forms and lengths; test multiple unseen probability structures; contrast greedy generation with genuine ancestral sampling. Do not substitute a mixture of forced greedy completions for sampling.

The ambitious discovery would be that representation changes systematically redirect learned behavior despite invariant solution-level supervision, with quantitatively predictable boundaries. Appendix E’s linkage sweep is a promising precursor. Another arbitrary heading reversal alone would not suffice.

## 4. Recover the inference-time demonstration—with its control

**Justified statement:** Training changes how often and in which direction writers initiate opposing copies; once such copies occur, changing the first distinguishing token can redirect them even without asymmetric training.

**Tempting overclaim:** The exchange identifies a unique internal mechanism installed by biased training, or provides a method for correcting errors.

Use a two-panel exhibit:

- **Incidence:** unequal-grade exact-copy pairs occur in 58.4% of OPPOSED opportunities versus 24.7% under symmetric training.
- **Redirectability:** on 2,221 common exact-copy disagreements, the grades exchange in 2,196 OPPOSED and 2,202 symmetric comparisons.

Annotate the broader experiment: 6,905/7,002 unequal-grade pairs exchange at \(j\), versus 357 one token later, out of 11,484 total pairs. Total accuracy barely changes. Explicitly mark the common-copy comparison as conditional and descriptive.

The symmetric control is what makes the demonstration scientifically valuable. It separates **learning which route to take from being redirectable once a route exists**.

## 5. Before training: spend analysis time first

In priority order:

1. **Recover the signed acceptance imbalance** from the 4,608 attempts, by judge, candidate identity and difficulty. Separate single-success from tie exposure. This most directly determines whether the lead is viable.
2. **Reconstruct actual GenSelect branch exposure**, including shared successors, unchanged draws, single-success position frequencies and list size. Only 364–367 of 753 ties changed labels. The supplied adjusted intervals do not establish negligible effects. Analyze Logged/Draw/Restore/Whole jointly rather than rerunning them.
3. **Decompose existing policy changes into gains, losses and invariance** on complete workloads. Estimate whether directional exposure predicts these changes beyond ordinary fit variability and solver strength.
4. **Recover matched-strength arm-level outcomes and retained update magnitudes.** Determine whether the experiment had usable signal before investing in further optimization controls.

**Go/no-go:** Proceed first with an inexpensive, naturally populated collection pilot. Advance to independent confirmatory training only if measurable directional exposure, a credible forecast and sufficient potential full-workload benefit coexist. If acceptance changes are frequent but cancel, or practical headroom is absent, redirect resources to the branching-theory experiment. Do not search for a more position-sensitive judge.

## 6. The eight-page paper I would want

| Page | Main argument |
|---|---|
| 1 | The paradox: randomized, verified collection can teach an unintended preference. |
| 2 | Original matched supervision design and choice-versus-continuation distinction. |
| 3 | Factorial reversal, independent transfer, and compact exchange/symmetric exhibit. |
| 4 | Verification-induced selection mechanism and measured natural exposure. |
| 5 | Prospective forecasts and independent collection design. |
| 6 | Full-workload consequences, strong baselines and corrections versus regressions. |
| 7 | Single-success versus tie factorial; token localization if supported. |
| 8 | Boundaries, implications for collection, related work and limitations. |

Move the elaborate heading experiments, scale sweep and most transmission studies to the appendix or a separate paper. Retain one concise computed-error example if space permits.

**My bottom line:** D already demonstrates that a tiny change in supervision can produce a spectacular behavioral difference. The outstanding discovery would explain how a training pipeline that appears to have made no questionable labeling decision creates that supervision in the first place—and show that knowing its origin lets us prevent real mistakes.
