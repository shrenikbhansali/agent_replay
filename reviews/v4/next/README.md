# What survives verification?

**Paper 1 research decision · 1 January 2027 UTC**

**Later update.** All 440 fits finished. See the [results](../../../results/v4/signed_advice/RESULTS.md) and the [new independent consultations](../ceiling/README.md) before using this earlier plan.

Develop a successor to [What Do Models Learn When Every Demonstration Is Correct?](../../../paper/correct/README.md) around a question that the current paper cannot answer.

> If a student learns only from a teacher's correct decisions, can we predict which bad advice it will follow from the mistakes the teacher made on the examples we threw away?

[Claude Opus 5.5, high](claude.md) and [Codex, extra high](codex.md) independently recommended this direction. Both see the stronger evidence today in [D, the one-token paper](../../../paper/safe-submission/README.md). D remains the submission choice. These were strategy consultations. The [independent blind scores](../correct/README.md) stand at Codex 4 and Claude 3.5 for D, and 4 and 3 for E. No new manuscript was scored or endorsed for an award.

[Experiment ledger](../../../results/v4/signed_advice/README.md) · [Student protocol](../../../prereg/v4_signed_advice.md) · [New evaluation questions](../../../prereg/v4_signed_bank.md) · [Quantitative forecasts](../../../prereg/v4_signed_forecast.md) · [Adviser substitution](../../../prereg/v4_signed_upgrade.md) · [Transfer without supplied answers](../../../prereg/v4_advice_tables.md)

## What the launch has already ruled out

The [verified bank and direct adviser scores](../../../results/v4/signed_advice/README.md#the-first-results-change-what-the-paper-can-claim) rule out a confirmatory interpretation of this wave. Only 26 of 10,529 problems qualified under the registered response format. The 32B adviser improved direct execution by 0.78 points, below the two-point gate. The broader adviser comparison remains a substitution test. A post hoc first-line interface recovers 526 conflicts, only 28 on MATH. No student score can repair those design limits.

**Use the current runs to decide which hypothesis deserves independent testing.** If the paired teacher contrast and controlled reliability curve agree across student families on the development and first-line panels, proceed to a new collection. If the conditional signature fails in both panels despite good response competence and precise intervals, invest in the one-token manuscript. If the estimates remain wide, report the uncertainty. Do not count the two overlapping interfaces as replications.

The next collection should make admission criteria observable before spending on students. On disjoint development questions, measure both proposers’ executable coverage and how often a single correct answer survives the literal filter. Fix an unambiguous calculator interface with a line terminator, validate both candidate parsers, and estimate full-workload gains and regressions for independently chosen advisers. Power the student comparison using paired variation over questions and seeds. Freeze the procedure, hypotheses and sample before exposing the new evaluation cohort. The remaining capped examples from these sources alone offer little assurance of enough hard MATH conflicts. Preserve the earlier record and use a genuinely independent benchmark cohort. Require demonstrated baseline competence and an adviser improvement over simple selection before claiming deployment value.

## The gap that changes the paper

Consider a problem with exactly one valid calculation. Randomly assign a user to endorse either calculation. Let a and b be the teacher's acceptance probabilities with helpful and misleading advice. Among accepted interactions, the fraction with helpful advice is a/(a+b). This identity says something about the retained contexts. It makes no prediction by itself about what a trained student will do.

In E, the fraction was 70.07% for OLMo 3.1 32B and 41.55% for Mistral Small 24B over the full display grid. Only OLMo qualified under that study's positive-only rule. For that teacher, students trained on the recorded advice were 13.25 points more sensitive to misleading advice for Qwen3-8B and 14.06 for OLMo 3 7B than students given a fair redraw. Sensitivity measures how often the student computes the specific wrong result with misleading advice minus how often it does so with helpful advice. Neither target number was written in the input.

There are two explanations for that difference. Successful examples may teach the student to trust advice. Alternatively, the student might follow suggestions anyway, with fair randomization teaching it to ignore them. The [old comparison against removing advice](../correct/CHECKS.md) gives −3.31 and +3.28 points respectively. Both intervals contain zero. The effect of a fair redraw is real. Its explanation remains open.

A reversal is much harder to explain away. If students learn the direction of the association, a teacher that tends to pass when advice is misleading should produce the opposite *change* in reliance. The stronger finding would be students that reliably work against suggestions. We measure both.

## Where the two consultations led

| Decision | Experimental consequence |
|---|---|
| Codex prioritized an opposite prediction under real teacher choices. | Preserve the previous Mistral stop. In a separately registered comparison, sample one display and suggestion per problem. Keep successful interactions under each teacher. Compare the original advice, a fair redraw, a shuffle preserving the success rate within correct position and letter, and removal. Pair everything else within teacher. |
| Claude prioritized a test independent of the teacher's preference for particular questions. | On the **same display**, require both teachers to succeed with either endorsement. Enroll 960 questions per seed with equal correct letter and position counts. Vary helpful advice from 10% to 90%. Add neutral mention and no-advice controls. This tests an imposed association. |
| Claude wanted a numerical prediction. | Use the earlier positive result and actual new enrollment counts to forecast four effect sizes. The negative extrapolation is the hard case. Compare with predicting zero and repeating the prior positive result. The forecast was recorded after launch and before development evaluations finished. |
| Codex prioritized decisions about upgrading an adviser. | Substitute a 32B adviser for a 7B adviser on a fixed sample of 1,024 questions, irrespective of either proposal's correctness. Measure both gains and regressions against direct execution, no advice and solo solving. This comparison still supplies two expressions. |
| Both wanted consequences beyond copying. | Apply the same adapters to a separate 930-question TabMWP pilot. Give only a qualitative interpretation of the threshold. Test the *specific* count implied by the error, then edit the table to separate a repeated answer from a new calculation. No proposals, answer hints or option labels appear. |

The logged and controlled experiments answer different questions. A teacher can accept one endorsement mostly on easy questions and the other on hard ones. That coupling survives sampling. Matching question IDs alone would allow different orders to enter the two groups. We verified **1,141** questions with at least one common display. The proposed 1,153 lower bound concerned overlap of question IDs, which is a weaker condition. Matching exact displays leaves 240 questions per position and letter cell. Within cells we randomize by a fixed hash, with no additional matching on difficulty. Cross-teacher raw accuracy differences still mix populations.

We kept all eligible teacher trials, including easy questions. Removing problems that both teachers always solve would magnify the association by changing the population. We reserved the equal-reliability source experiment below for a separate test. The table pilot addresses the copying objection directly while avoiding the ambiguity of giving the model a wrong numerical hint that it can repeat.

## A stronger comparison emerged from the teacher audit

![Matched teacher acceptance and the observed distribution of helpful advice in training](selection.png)

[Figure PDF](selection.pdf) · [Regenerate the plot](figure.py)

What if two teachers are **equally accurate on each display** and every paired student receives the very same questions, labels and verified answers? We can test that with the teachers' actual decisions. Under a fair suggestion, both models have a 50% chance to pass on the 1,194 displays in the highlighted cell. Each succeeds when the other fails. That is 859 distinct problems. Neither teacher's name appears in the student prompt.

| OLMo succeeds under ↓ · Mistral succeeds under → | Neither suggestion | Helpful only | Misleading only | Both |
|---|---:|---:|---:|---:|
| Neither suggestion | 88 | 0 | 56 | 19 |
| Helpful only | 787 | 17 | **1,194** | 1,971 |
| Misleading only | 0 | 0 | 0 | 0 |
| Both | 93 | 1 | 533 | 2,333 |

[Recompute the joint table](selection.py) · [Counts and matching capacity](selection.json) · [Separate protocol](../../../prereg/v4_same_acceptance.md)

The [new replay](../../../src/v4/same_acceptance.py) keeps the entire equal-acceptance subset, including 2,333 displays on which both succeed with either suggestion. A shared random draw determines retention. Each teacher supplies only an endorsement it actually accepted. This preserves its marginal sampling rule on the selected displays. On the ten fixed draws the mean retained size is 731.2 questions. The helpful-advice rates are 59.97% and 39.35%. Both students also receive a 50% redraw condition. The identity of the retained questions, displays and targets is verified by hash.

This is a candidate for the opening figure if the prediction survives. The independent variable is which version of the context survives verification. The comparison is a controlled selection on both teachers' behavior. It cannot tell us how common this situation is in deployed pipelines. It adds 60 fits, uses the same transfer bank, and leaves the unrestricted teacher test intact.

## What would change the decision?

| Observation on an adequately powered independent bank | Defensible next manuscript |
|---|---|
| Both predicted teacher effects in both students, plus a controlled increase and outright reversal at low reliability | Lead with the verification paper. Show which error contrasts the retention counts forecast and which they miss. Establish predictive accuracy independently of the sign test. |
| Opposite changes relative to Fair, with absolute sensitivity remaining positive | Report increased and decreased reliance. Reserve claims about learned opposition for negative absolute sensitivity backed by the component errors. |
| Only the controlled experiment reverses | Lead with conditional supervision and matched marginals. Treat the logged teacher experiment as a boundary on prevalence and transfer. |
| Fair suppresses susceptibility and high reliability looks like neutral mention, with tight intervals and no reversal | Return to D plus E's moving boundary. Explain why randomized advice can reduce following at the cost of useful information. |
| Small strata, wide intervals, poor competence or missing receipt checks | Unresolved. Keep D pinned. Publish the uncertainty and identify which new independent data would improve precision. |

The four teacher effects need their predicted signs with 98.75% paired intervals excluding zero. The six controlled checks use 99.167% intervals. A reliability-only explanation needs each relevant residual's 90% interval inside ±4 points. Separate harm under bad advice from loss of benefit under good advice. Report complete traces, validity, paraphrases, and unaided performance even when they disagree. Claims about a *better* adviser require a measured improvement in direct execution. A deployment recommendation also needs absolute utility versus simple policies.

## Structure of the next eight pages

1. **The puzzle.** Open with two teachers, all retained answers correct, and arrows from their acceptance rates to the signed student predictions. Put observed intervals next to predictions only once the independent analysis finishes. If it fails, show the failed prediction.
2. **What to measure before training.** Separate the distribution of prompts surviving acceptance from the conditional answer distribution given each prompt. Use the two-heading example as a compact demonstration of what counts miss. Keep the corrected 1,998 SQL and 108 APPS switches distinct from the 1,854 exact-copy switches.
3. **Where credit matters.** Restore D's factorial comparison and T11's single-success intervention, including the failed comparison of contributions. Give the moving boundary as a sign prediction. The expression q + ρ − 1 admits a simpler additive interpretation. Show the decoding intervention with the symmetric control. The later intervention destroyed the sole success in 4,524 of 7,002 unequal pairs. Its low swap rate does not mean it was harmless. These are [retrospective transitions](../correct/CHECKS.md).
4. **What the students learn.** Show the two teachers and the controlled reliability curve on the same scale. Include absolute sensitivity under neutral mention and removal. Plot all seeds. Compare logged effects with rate-matched effects on *the same ten seeds*. Use all twenty pairs for each main teacher contrast.
5. **What changes in use.** Put the full-sample adviser substitution next to the table pilot with no supplied calculations. Follow [R12](../../../paper/v3/upgrade.pdf) in giving absolute performance and simple baselines. Include the full public-list comparison and its accuracy cost. Preserve the original negative and mixed results.
6. **What to log and what to change.** Log failed teacher trials, measure how retention depends on context, and test reassignment on the same targets. State when this loses useful signal. End with what remains unknown about naturally occurring hints, sampling, scale, and generalization outside numerical choice.

## A warning from the base models

The [longer-answer check](../../../results/v4/signed_advice/README.md#what-the-table-baselines-show) showed a sharp gap between following the requested response format and solving a table problem. On the affected no-hint questions, unadapted Qwen scored zero under the single-number rule even with 1,024 generated tokens. Its last written number matched the answer 94.87% of the time, averaged equally over table types. This second grade is permissive. In a future natural-language experiment, allow reasoning, extract the answer separately, and validate the extraction against a manually checked sample. Preserve the short-format pilot as planned.

## Beyond this run

The most ambitious claim requires connecting the last two tests in **one** evaluation. A strong interaction when expressions are supplied and a separate table effect under scripted comments do not establish the value of improving a real adviser when the student has to derive the answer itself.

* **If directional transmission replicates**, freeze an adviser substitution on a genuinely new document collection. An adviser gives one qualitative premise without an answer or expression. Retain failed suggestions. Verify the original and counterfactual conclusions independently. Use the same documents across advisers, hold out document families, and require adequate competence with the premise specified correctly. Power a two-point full-workload interaction from pilot disagreement rates before opening the test. Compare with solo solving, ignoring and always following the premise.
* **If a global reliability audit misses much of the effect**, run Codex's conditional experiment. Balance two named channels. Swap 70/30 and 30/70 reliability across histories while keeping aggregate reliability exactly 50%. Test whether the within-question difference in error sensitivity between channels reverses. This is a controlled test of an audit's blind spot.
* **For a nomination case**, Claude wants an independently successful magnitude forecast and a consequence in independent reasoning. Codex wants a material, confirmed change in the value of upgrading an adviser beyond supplied solutions. Both leave a gap around real collection frequencies. An anonymous audit and reproduction package should make the tests useful outside this paper. Repeat blind reviews on a single frozen PDF after the results settle.

## Consultation record

Both agents received the same [role](ROLE.md), [question](REQUEST.md), four manuscript texts, four earlier reviews, original positive-only protocol and post-review checks. The [manifest](manifest.json) records the model versions, effort, times, inputs and responses. Its request digest covers the combined packet, with the question at each end. Both packets and both responses were rechecked against those hashes. This is an internal strategy record and belongs outside the anonymous submission.
