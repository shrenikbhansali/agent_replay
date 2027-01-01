# Is there a discovery worth another campaign?

**Paper 1 · 1 January 2027 UTC** · [Read the pinned paper](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/paper/extensions/training.pdf) · [Anonymous version](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/reviews/v4/extensions/training/anonymous.pdf)

## Which paper would we submit?

**D remains the choice.** The [decision rule](../../../paper/safe-submission/README.md) requires first independent overall scores of at least 4 from both readers on the same anonymous PDF, or an explicit Outstanding Paper recommendation for the completed work. The [four-way comparison](../comparison/README.md) picked D and the [later historical review](../correct/README.md) split. We use the original blind scores to decide.

| Paper | Codex, blind | Claude, blind |
|---|---:|---:|
| [D · One Token of Training Credit Can Decide When a Model Copies the Wrong Program](../extensions/training/anonymous.pdf) | [4](../extensions/training/codex-initial.md) | [3.5](../extensions/training/claude-initial.md) |
| [E · What Do Models Learn When Every Demonstration Is Correct?](../correct/anonymous.pdf) | [4](../correct/blind-codex.md) | [3](../correct/blind-claude.md) |

The [earlier oral recommendations](../outstanding/README.md) came in discussion after the blind reviews. No new manuscript incorporates the results below. The two consultations here are strategic advice and carry no new score.

## What changed since the last decision?

The [previous consultations](../next/README.md) favored testing whether a teacher's errors on discarded examples predict which mistakes a student learns from the successes. We completed [440 fits](../../../results/v4/signed_advice/RESULTS.md). We have evidence that training history affects how much a student listens. The claim that a student learns to *reverse* systematically wrong advice failed.

The strongest control held the teacher's chance of succeeding fixed on every included display. Training questions, candidate expressions, target traces and optimization were shared. Only the endorsed letter could differ. Helpful endorsements still occurred about 60% versus 39% of the time. On 526 conflicts, students differed by less than 0.2 points in average accuracy with a fair mix of helpful and misleading advice. With misleading advice alone, the gap was 5.1 points for Qwen and 3.8 for OLMo. The effect went the other way with helpful advice. These observations do not establish equivalence, a net cost, or a benefit to deployment.

That comparison is **exploratory**. The registered proposal format yielded only 26 usable conflicts. Taking the first complete line instead yielded 526, including all 26. On the unconditioned workload, the adviser comparison fell short and a fixed proposal beat either adviser. A proposed test without supplied calculations had very low competence. These limits matter more to the decision than the number of trained adapters.

## Where the advisers disagree

[Claude Opus 5.5 High](claude.md) would submit D and stop major investment in this paper. Claude would reopen D for evidence that a natural choice among correct traces predicts errors when learners generate their own solutions without seeing proposals. Even then, a strong blind review looks more attainable than an award. The public one-label intervention has already been weak. Claude sees a different, potentially important result in the failure to learn to invert advice.

[Codex](codex.md) would give D one last test. Can a third proposal that the writer never chooses change the winner between two unchanged proposals? It predicts which wrong answer will win from the probability attached to shared opening tokens. Codex also spotted the advice asymmetry independently, but puts it behind the third-proposal test and a separate study of when trained writers lose the ability to reject all bad proposals.

Both would end the teacher-filtering campaign as a path to a better submission. Neither recommends Outstanding for the work in hand. Neither thinks the proposed controlled discoveries alone would earn it.

## My decision

**Keep D frozen. Give the third-proposal prediction one bounded feasibility test.** The next paper must answer a question someone could use to predict and prevent a real error. The useful standard is whether we can tell, *before changing an input*, that an irrelevant edit will make one writer abandon the correct solution, another writer stay with it, and a change in decoding prevent that specific failure. A large response to editing a prompt by itself is too easy to explain.

Keep the advice finding separate. It is worth checking with the existing fits because both advisers found it surprising. It becomes a different paper only if it survives an especially strong alternative explanation below. Leave the new filtering results out of D. Retire the current adviser comparison and the search for a universal advantage per unit of gradient.

### Bet for D · Can an answer that never wins decide who does?

Suppose three solutions A, B and C have estimated probabilities 0.44, 0.36 and 0.20. Only A is correct. If the three start differently, greedy decoding favors A. If B and C share the same opening, that opening can collect 0.56, then B can beat C. A and B never change. C can make B win without ever being chosen itself.

The arithmetic assumes fixed probability on each complete alternative, a closed candidate set and the indicated token splits. Real writers can change their preferences, invent other continuations or fail to finish. **Predicting the error from a separate rendering is the research result we need.** Calculating it from the edited prompt's own logits after the fact would be circular.

**What is already known.** In [D's follow-up](../../../paper/extensions/training/additional.tex) reducing 256 lists to pairs changed the training-order effect by 26.17 and 30.47 points, confounding competition, length and spacing. The [139-list pilot](../../../results/v4/split-credit/README.md) altered supervision where valid solutions split and reduced order dependence while slightly lowering accuracy. The [256-question local test](../../../results/v4/late-choices/README.md) forced the prefix and changed the competitor. [Earlier likelihood work](../../../prereg/v4_mode_probability.md) tested fitted probabilities with four artificial headings. None establishes the proposed prediction for free generation on an edited third alternative.

**First test, in order**

1. **Count usable cases before refitting.** Use development stems only. Screen the GenSelect lists for one right and two distinct wrong answers, a natural place for a meaning-preserving change to C, identical A and B strings, stable tokenization of the intended branch, and sufficient cases for predicted switches and nonswitches. Check the fraction of ordinary unedited lists with this geometry. If vanishingly rare, stop the proposed practical argument. The ICE folders for the original [full-answer runs](../../../src/v4/wild_run.py) and [split runs](../../../src/v4/split_fit.py) contain outputs and receipts, without saved adapter weights there. Verify the exact model objective and weights before reuse. Budget for one logged-policy refit per family if needed, only after the census.
2. **Make a prediction that could fail.** On a separate rendering with distinct openings estimate complete candidate probabilities including termination, the probability of other strings and uncertainty via sampled generations. Freeze which edit should move A to B and which should leave A ahead for each writer. For a clean three-leaf tree, predict the switch when A exceeds B, B exceeds C, but B and C together exceed A. Include matched cases just below that threshold and an equally similar edit after C has diverged. Fix an uncertainty band and report forecast coverage. Do not select on responses to the test edits.
3. **Test the predicted transition.** Alternate whether C shares A's or B's opening. Counterbalance position, length, token count and lexical similarity. Verify the edits independently. Compare the fraction switching from correct A to the specified wrong B across forecast groups and against the late edit. Count reverse switches, selection of C, invalid answers and novel continuations in the original denominator. Score the same edit with an index-only selector. Check that sampled shares of the complete alternatives remain sufficiently stable within a prespecified tolerance to justify the forecast. A switch driven by changed candidate preferences is compatible with ordinary prompt sensitivity.
4. **Stop early.** Codex suggested a ten-percentage-point excess in predicted switches over matched controls as a pilot hurdle. I would require it in both Qwen and OLMo, adequate precision, and an advantage over slot, text similarity and independent whole-answer ranking. If there are too few usable cases, the edits change the underlying ranking, or the matched late edit explains the result just as well, close this bet. This is a proposed decision rule, not a registration or an observed effect.

**For a materially stronger blind submission**, predict the actual errors prospectively on independent problem groups in two domains with fresh proposers and multiple trained seeds. Start with APPS or TACO and new GenSelect math stems, then database-disjoint BIRD if coverage supports it. Include Qwen, OLMo and a competent third family. Reserve an unmodified workload before development. Report uncertainty over seeds and problems or databases. Require an especially discriminating prediction where the same edit changes one model's winner but leaves another's intact. To address Claude's main objection, include an output that requires calculating a result absent from all proposals or solving without presented alternatives. A writer that only reproduces a proposal still leaves a substantial limit on the claim.

**For Outstanding consideration**, show that this mechanism explains a material share of errors on ordinary unedited lists in a competitive system. Identify the cases beforehand, demonstrate a targeted rescue, and measure regressions on everything else. Compare scoring complete solutions or selecting by identity against ordinary decoding, the best single solver, voting and any usable execution check at equal cost. Preserve valid evidence use and solo competence. Report unconditional accuracy, natural prevalence and cost. A controlled crossover alone would leave Claude's practical objection in place. If practical gains do not survive these comparisons, keep D as the submission choice.

### Separate question · Why is bad advice harder to exploit than good advice?

Both advisers independently picked out the failed reversal. Advice that is right 10% of the time is potentially as informative in a binary choice as advice that is right 90% of the time, provided the student learns to choose the opposite. Yet the low-reliability students barely followed the suggestion and showed no reversal. On the **500 additional** conflicts, reweighting helpful and misleading outcomes as if test advice independently had training reliability gives Qwen 64.2% versus 75.3% and OLMo 51.7% versus 64.9% for the 10% and 90% conditions. This is a hypothetical mixture of measured outcomes on selected conflicts. It does not measure live adviser accuracy.

[The accuracy comparison on all 526](../../../results/v4/signed_advice/RESULTS.md#retrospective-check-on-the-choice-of-metric) shows why we should be skeptical. The student trained without advice already favors it. One epoch moves the helpful-minus-misleading accuracy gap about 20–27 points either way relative to that baseline. Nearly symmetric learning around a positive starting point can look like a refusal to invert. Remove also changes training inputs, so measure the initial preference directly.

* **Existing models first.** The 20 low-reliability adapters on ICE are intact. Check training fit with the endorsement toggled on the same question and under swapped positions and letters. Measure both choice probabilities and free answers. Getting a familiar training item right could reflect memorization or solving it independently. A claim about failure to generalize inversion requires evidence that the student learned to use the inverse relation on training examples.
* **Only if warranted**, compare one versus three epochs, 0/10/50/90/100% reliable cues, plain endorsements versus arbitrary markers and an explicit instruction to choose the opposite. Match update budgets. If longer exposure restores inversion, or the model cannot perform the instructed operation, stop the strong generalization claim. If the model inverts an arbitrary marker but fails to invert a user endorsement, test whether its prior tendency to agree with users explains the difference. Use probability-level and sampled outcomes to check whether greedy decoding alone creates the pattern.
* **Escalate only for a persistent, consequential difference.** Test held-out math, SQL and language questions with independently checked task competence, high valid-response rates, diverse model families, new cue types and an actual unreliable source. A compelling result would predict the failures and restore useful skepticism while preserving the benefit of reliable advice. Claude would also require evidence across training objectives to advocate for an award.

## Record

[Identical request](REQUEST.md) · [Role](ROLE.md) · [Inputs, timestamps and SHA-256 hashes](manifest.json) · [Aggregate results](../../../results/v4/signed_advice/readout.json)

Each adviser received the text of D and E, their blind reports, the earlier author checks, the relevant protocols and the completed aggregate readout. Neither saw the other's new answer. Run `python3 reviews/v4/ceiling/check.py` at this commit with Poppler installed to check the two packets, replies and principal numerical identities. No new training, paper revision, submission or blind scoring was performed in this consultation.
