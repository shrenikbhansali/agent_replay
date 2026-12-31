# Paper 1 after the teacher transfer experiment

**[Follow-up with the completed no-advice evaluation](../conditional/README.md)**. The prompt experiment below has finished. Qwen reproduced the two solo gaps, OLMo did not, and neither Qwen panel met the recovery criterion.

31 December 2026 UTC · [Saved Paper 1](../../../paper/safe-submission/README.md) · [Assignment and evidence](REQUEST.md) · [Claude Opus 5.5 High](claude.md) · [Codex](codex.md) · [Input and answer hashes](manifest.json)

**The current submission candidate is still draft D, _One Token of Training Credit Can Decide When a Model Copies the Wrong Program_.** It is the manuscript both advisers called a “clear oral” in the earlier strategy round. The new studies have yet to earn a change of headline. No revised manuscript was submitted for a blind score in this round.

## What each judgment covered

| Occasion | What the reviewers saw | What they said |
|---|---|---|
| [Blind first reads](../extensions/README.md) | Anonymous expanded manuscripts, individually | On D, Codex gave 4/5 overall and high oral potential. Claude gave 3.5/5 and modest oral potential. |
| [Four-way comparison](../comparison/README.md) | Two topics and two versions of each | Both independently ranked D first. B was the original training draft. |
| [Outstanding Paper strategy](../outstanding/README.md) | Full D, rendered main pages, additional evidence and each reader’s prior advice | [Claude](../outstanding/claude.md#0-bottom-line) and [Codex](../outstanding/codex.md#what-already-makes-d-a-clear-oral) each called D a **clear oral**. Both wanted a further discovery for Outstanding Paper. |
| [Current direction review](REQUEST.md) | Selected sections of D, protocols and all four new transfer estimates, including failures | Codex advocates serious oral consideration for the controlled result. Claude would decline an oral on the evidence presented in this round. Neither would nominate for Outstanding Paper now. Neither assigned a new manuscript score. |

These are simulated reviews. The earlier oral endorsements and the independent blind scores answer different questions. The target of two blind scores of at least 4/5 remains open. For this round the reviewers received the same [role](ROLE.md) and evidence, without prior scores, access to tools or one another’s answer. Run `python3 reviews/v4/inheritance/verify.py` to reconstruct the inputs from the pinned commit and check the saved answers.

## What changed scientifically

The controlled experiment still carries the paper. Moving training credit at the first difference between accepted solutions reversed predictable errors on 456 of 957 programming problems in at least one paired fit. Delaying the intervention left two such problems. The 456 counts opportunities across fits. It is not a per-reader error rate. The arithmetic experiment predicting a wrong number absent from the prompt and tracking operand edits is the strongest existing evidence beyond verbatim copying. Keep the inference-time demonstration experiment with its symmetric control as a second route.

The [teacher study](../../../results/v4/award/TEACHER_REPLAY.md) shows that collection can supply a large amount of order-dependent supervision. On MATH a Mistral Small 24B teacher achieved 709 versus 713 passes across 1,300 original and reversed lists. It switched between distinct passing solutions on 572 lists. To measure inheritance, aligned students saw the teacher’s own display and answer. Crossed students saw those two passing answers exchanged. This changes the association for entire replies and leaves open which tokens matter.

The [student test](../../../prereg/v4_teacher_student.md) covered 24 fits, three paired seeds per family and domain. Each domain had 384 development questions. Measure the accuracy advantage of putting the improved solver pair first versus last, then subtract that advantage for crossed training from the advantage for aligned training. All values below are percentage points. [Full results, baselines and per-seed estimates](../../../results/v4/award/replacement.json)

| Domain and student | Difference [descriptive 95% interval] | Adjusted lower bound | Exact correct copies | Other correct replies |
|---|---:|---:|---:|---:|
| MATH Qwen3-8B | 1.91 [−1.74, 5.56] | −2.26 | 4.25 | −2.34 |
| MATH OLMo 3 7B | 3.82 [0.52, 7.55] | 0.09 | 7.12 | −3.30 |
| TACO Qwen3-8B | 4.86 [−2.43, 12.76] | −3.65 | 5.47 | −0.61 |
| TACO OLMo 3 7B | 6.77 [0.17, 14.58] | −0.78 | 7.38 | −0.61 |

**Neither domain passed.** Both families had to reach five points with every seed positive and a positive one-sided lower bound adjusted across four panels. The copy contribution exceeded the total in each panel. The stronger results on selected disagreements cannot replace the full workload. Voting already solved 297 of 302 selectable MATH questions. Anonymous public-test execution reached 44.14% on TACO against 28.56–32.77% for trained readers. Different proposal truncation rates complicate interpretation.

The separate [composition experiment](../../../results/v4/award/composition.json) also missed its predicted positive effect in the three new pairs, with −0.69 points in Qwen and −2.00 in OLMo. The [earlier controls](../../../results/v4/award/controls.json) and [forced readout](../../../results/v4/award/readout.json) do not support a general synthesis claim.

## How to spend the next experiments

**Claude’s priority is to check whether students can still solve alone.** On the earlier solo MATH prompt, Qwen accuracy was 76.30% before training, 43.23% aligned and 19.10% crossed. Exact returns of just the question or user message accounted for 0/384, 325/1,152 and 617/1,152 responses respectively. The trained counts include three seeds. A format failure could produce this observation. OLMo did not show this echo pattern.

A [retrospective check](../../../results/v4/award/fallback.json) found 267 original TACO problems where all four proposals terminated and all failed. Qwen reproduced a wrong proposal verbatim on 6.0% before training, 84.0% aligned and 85.4% crossed. OLMo went from 0.7% to 66.0% and 63.3%. Both histories teach imitation. The similarity across histories leaves generic fine-tuning as an explanation. On upgraded MATH, zero of the 82 all-failing lists had four terminated proposals. Avoid interpreting that subset as a clean test of unaided ability.

- [Submitted on ICE](../../../results/v4/award/absence-jobs.json) · [Protocol](../../../prereg/v4_absence.md) · [Diagnostics](../../../prereg/v4_absence_diagnostics.md). Two base readers and twelve saved MATH adapters, 128 more MATH and 128 GSM8K questions, four prompts each. Compare original solo, a problem header, an empty list and a fixed five-token answer starter. Report strict and lenient grades, echo rates, caps and paired differences. These are development panels. No additional training or reserve access.
- If an answer starter restores performance, describe elicitation sensitivity. If impairment persists, test matched no-advice, all-wrong and one-good inputs, plus edited errors and single-solution training controls across independent domains. Require an advantage over simple shuffling, redrawing, rehearsal and prompt changes before arguing that a training intervention is useful.

**Codex’s priority is to remove the teacher’s association at the first differing token.** Cross aligned versus half-aligned, half-crossed loss at the first difference with the same two choices everywhere else. Compare full alignment with full neutralization, then compare neutralizing the first token with neutralizing its complement. Predict specific wrong values before seeing the student and vary numbering independently of order. Keep mean accuracy and fallback performance as separate outcomes.

- [Feasibility check](../../../prereg/v4_credit_opportunity.md) · [Counts](../../../results/v4/award/fallback.json). On the first Granite draw, 42 of 802 previously collected MATH lists had a uniquely identifiable wrong number at either end. There were 48 eligible endpoints. Averaging reversals bounds a single arm’s absolute signed rate at 48/(2 × 802) = 2.99 points. The bound for a difference of two arms is twice as high. A second draw yielded 53 eligible lists and a 3.62-point single-arm bound.
- Hold the proposed 48 fits until an independent benchmark offers enough support, at least 1,200 fresh groups for this design, gradient checks and an adequate precision calculation. A retrospective two-slot measure on the earlier 384 mixed lists gave +2.78 and +2.69 points for Qwen and OLMo. Exact copies alone contributed +2.91 points in each. That comparison cannot answer the proposed neutralization question.

**Decision for the paper.** Keep D as the baseline. The strongest outstanding-level extension would predict a concrete error from a real collection process, remove its cause and outperform simple remedies while preserving independent solving. The current experiments establish exposure and bound the claims about transfer. Neither general loss of competence nor a practical remedy has been established.
