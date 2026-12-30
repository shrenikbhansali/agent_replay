# Two ways to remove the shortcut at evaluation

Working proposals for discussion. No outcomes, extra fits or reserve access. In the [collection plan](../../../../PAPER_V4_COLLECTION.md), L retains the original displays of verified successes, S redraws single successes, T redraws ties and B redraws both. J1 restores the observed position counts but randomizes the assignments within strata. Only the training presentation changes across those conditions.

## Give the student one answer at a time, from the same solver

On each MATH or APPS problem, take two independent samples from **one** solver. Reuse evaluation proposals from different banks where the draws are independent. Pick the two bank IDs before observing grades. Never pair answers across questions. Prompt the frozen student separately with each candidate, with no position, generator name, competitor or request to reproduce text. Use the difference of the pass and fail log likelihoods. Average over counterbalanced label mappings and report each mapping. Submit the higher-scored candidate, breaking exact ties by a common independent coin. Charge both calls.

Measure final success over all questions and ranking on pairs with exactly one pass. Changes in success must come from the latter. With one common evaluation panel the workload gain equals the conflict fraction times the conditional gain. Report the denominator and identity as an implementation check. Compare S with L, J1, T and B on the same pairs. A single order bonus, a constant source prior and any strictly increasing recalibration of the same scalar score cannot change which answer wins. An S gain over L that vanishes against J1 weakens a skew explanation.

A change in ranking can still reflect length, malformed text, conventions of one generator, style or prompting. Check within complete, length-matched pairs, both label orientations, another solver and new proposer families. Include format, length and public-test rules and an independent trained verifier. Bound claims to useful ranking on this interface. This test cannot show that the writer actually reasons or prove how it decides when seeing both answers.

## Require the same two answers to exchange correctness

A single operator edit can signal a broken program. Instead build a **crossed diagnostic** on development items alongside natural pairs. Construct two task variants q and q′ and two fixed solutions u and v. Verify the four cells externally. Only u passes q, only v passes q′. Keep **the exact same solution bytes** in both evaluations. The student sees one task and one solution at a time. No answer key, numbering or competing proposal. Balance which variant was authored first. Keep variants together across splits. Include independently authored examples where both variants have comparable surface form. Exclude accidental lexical giveaways by construction and test cheap token and operator matching explicitly.

For code use adjacent contracts with a shared signature, such as counting a range with one boundary changed, with independent reference implementations and tests that exercise the difference. For math use matched numerical word problems varying a relation which changes the correct evaluated expression. Require independently checked rational answers and omit verbatim problem restatements. Mark these as constructed diagnostics, separate from unedited benchmark accuracy.

Let f(q,u) be the isolated pass log odds. Compute

~~~text
H = [ f(q,u) − f(q,v) + f(q′,v) − f(q′,u) ] / 2.
~~~

Task-only or answer-only additive terms cancel in H. Show both rankings, the fraction of families that reverse correctly twice and the mean per-task win over the two variants. A scorer that always prefers one solution ranks at chance on the per-task average and cannot get both right. H can shrink from a temperature change. Both-correct rates can change from shifting an answer threshold on top of genuine content sensitivity. Neither metric alone identifies better learning. Report both, check held-out templates and a development-calibrated affine account, use a common positive scale check, and keep natural same-solver decisions as the main outcome. A positive interaction could still reflect shallow task–answer matching. It cannot prove general reasoning.

## Stronger test of productive information use

On natural zero-pass cases compare assisted minus unaided success across histories and against the untrained prompted base. This measures distraction or repair relative to going alone. A specific test of productive use needs additional control. For example, randomly supply complementary verified partial results, neither sufficient alone, with the answer absent. Compare both against each alone, matched uninformative inputs, and an oracle. Intervene on each input and require predicted changes in the outcome. Keep that separate from the selection claim and establish competence on development first.
