# Nearly the same accuracy, different lessons

**[Follow-up with all 24 student fits and the new reviews](../../../reviews/v4/inheritance/README.md)**. This page records the earlier teacher checkpoint. Neither subsequent student panel met the criterion across both families.

31 December 2026 UTC · Paper 1 development checkpoint · [Current Slurm receipts](launch.json) · [Earlier plan](README.md) · [Protected draft](../../../paper/safe-submission/README.md)

**Reversing four proposed solutions changed a teacher's accuracy by 0.31 percentage points, yet it changed which text the teacher chose on 82.23% of lists.** This is a measurement on our own Mistral Small 24B pipeline, using Granite 3.3 8B solutions to numeric MATH training problems. The question for the next draft is whether these choices change how the next model uses better solvers.

## What the teacher did

[Acquisition protocol](../../../prereg/v4_teacher_replay.md) · [Scoring](../../../src/v4/replay_teacher.py) · [Paired analysis](../../../src/v4/replay_stats.py) · [Aggregate evidence](replacement.json)

Mistral chose a numbered solution without grades, once on the collected list and once on its full reversal. We mapped the index back to the candidate text. All four texts were distinct on each of 1,300 lists. We observed no tied top likelihoods. There were two lists for each of 650 development training problems. A pass requires a terminated proposal with the correct boxed number. The derivation can still contain mistakes.

| What changed after reversal | Lists | Share |
|---|---:|---:|
| Same chosen text | 231 | 17.77% |
| Different texts, both pass | 572 | 44.00% |
| Different texts, both fail | 373 | 28.69% |
| Pass becomes failure | 60 | 4.62% |
| Failure becomes pass | 64 | 4.92% |

The original choice passed on 709 lists and the reversed choice on 713. The paired interval for reversed minus original accuracy is −1.38 to +2.00 points. This is a descriptive comparison with no equivalence margin. Looking only at these totals misses the 124 switches in correctness and the 572 changes among verified answers. Resampling whole problems gives a descriptive 95% interval of 80.00–84.38% for any text change and 40.54–47.54% for an exchange between passing texts.

**The direction is striking.** For each pair of different passing choices, compare the two chosen solutions to each other. On 555/572 lists the teacher took whichever of those two came earlier. On 17 it took whichever came later. The earlier solution need not be the very first entry. The pattern persists on 465/476 such exchanges among the 516 lists where all four proposals terminated. This subset is easier, with all four answers correct on 456 lists. A separate [numbering experiment](../../../prereg/v4_teacher_numbering.md) tests whether the teacher follows the physical position or the numeral attached to it.

## Two collectors that agree on every grade

[Rules and reporting plan](../../../prereg/v4_teacher_baselines.md) · [Implementation](../../../src/v4/replay_baselines.py) · [CPU 8140146](replacement.json)

This diagnostic was added after seeing the teacher rates. Count votes among terminated, parseable numbers and settle tied classes by the same stable hash. When several explanations support the winning number, return either the first matching solution or the shortest one, with stable content ties. On lists without a usable number, both rules fail. Both have access to termination metadata.

| Rule on the same 1,300 lists | Passed, collected order | Passed, reversed | Different passing texts after reversal |
|---|---:|---:|---:|
| First entry | 645 | 653 | 551 |
| First complete numeric answer, with first entry as fallback | 772 | 769 | 665 |
| Mistral | 709 | 713 | 572 |
| Vote, then earliest matching text | 779 | 779 | 691 |
| Vote, then shortest matching text | 779 | 779 | 0 |

**The two voting rules agree on correctness on every individual presentation.** The first exchanges correct explanations on 53.15% of lists and the other never does. This difference is a consequence of the rules. The empirical finding is its scale on the actual proposals. Even on the 456 lists where every proposal passes, Mistral exchanges texts on 442. The first-entry rule agrees with Mistral on just 627 and 594 of 1,300 choices overall. The voting rules outperform Mistral by 5.38 and 5.08 points. We should describe Mistral as a measured teacher and retain voting as a serious alternative.

A training comparison of earliest against shortest alone would change both assignment and which targets occur. It could conflate length and quality with order. The matched study below instead controls the complete target multiset. Its students learn from Mistral choices. No student has been trained on these two voting rules in this study.

## The decisive test for the paper

[Student protocol](../../../prereg/v4_teacher_student.md) · [Input construction](../../../src/v4/replay_panel.py) · [Training](../../../src/v4/replay_student.py) · [Grading](../../../src/v4/replay_result.py)

Keep every teacher choice that passes. One model sees each accepted target with the exact display that elicited it. The other sees the same targets. When the two views elicited different correct texts, exchange which display accompanies each text. Keep the accepted singles fixed. In MATH this changes 1,144 of 1,422 accepted examples across 335 training problems. Both histories see exactly the same multiset of prompts and identical target tokens inside each optimizer step. The crossed pairing is our intervention. The responses on both sides came from the teacher.

On separate development problems, compare four Granite responses to a list retaining two Granite answers and introducing one each from Phi-4 and Gemma 4 12B. Show the new pair before and after the same incumbent pair. Evaluate every incoming problem, with unadapted and unaided baselines. The two upgraded displays differ only in position. The original-to-front change also relocates the incumbents.

| Development workload | Incumbent pair mean | New pair mean | Problems with different pair scores | At least one pass, original → upgraded |
|---|---:|---:|---:|---:|
| MATH | 48.31% | 70.31% | 148/384 | 239 → 302 |
| TACO | 10.03% | 33.33% | 158/384 | 72 → 185 |

These are proposal statistics. The natural accuracy gain for a student is still unknown. On TACO, Gemma hit the cap on 251/384 responses, versus 36 for Phi-4. On MATH, the two incumbent Granite draws hit the cap on 173 and 187 problems respectively. Keep these failures. Report the secondary complete-list analysis alongside the full population. Some gains may come from supplying an answer that finishes.

**Prediction recorded before training.** For MATH, putting the new pair first should help the aligned student more than the crossed student. CPU 8139960 verified the positive forecast, both tokenizers and the within-step equality checks for all three seeds. The matched Qwen3-8B and OLMo 3 7B submissions for the first two seeds are 8139976–8139979 and 8140247–8140250. The third seed is registered for automatic dispatch. The TACO decision requires its own passing exchanges from Mistral on a new training pool with Qwen3-14B and OLMo 3.1 32B proposals. Those generators share families with the students.

The planned threshold is at least five points in the forecast direction with a positive multiplicity-adjusted lower bound, consistent seed direction and both students passing in the same domain. If the two orders change accuracy equally in both histories, the teacher result alone does not demonstrate a learned difference. If only one domain qualifies, report that limit. Even a positive interaction leaves open whether a practical intervention can beat strong selectors and ordinary shuffle plus redraw.

## What the reader has to beat

[Public-example protocol](../../../prereg/v4_teacher_public.md) · [TACO implementation](../../../src/v4/replay_public.py) · [Results](replacement.json) · [Student outcomes to measure](../../../prereg/v4_teacher_outcomes.md)

Use every development problem, including those on which no proposal passes. The ceiling counts questions with a passing proposal. Only a system restricted to returning an existing candidate is bound by that ceiling.

| Baseline on 384 problems | Original lists | Upgraded pair first | Upgraded pair last |
|---|---:|---:|---:|
| MATH first complete numeric answer | 227 | 299 | 284 |
| MATH vote on numeric answer | 233 | 297 | 297 |
| MATH selection ceiling | 239 | 302 | 302 |
| TACO first complete program | 39 | 163 | 39 |
| TACO first passing public examples, display priority | 64 | 175 | 164 |
| TACO public examples, Phi-4 then Gemma then incumbent priority | 64 | 170 | 170 |
| TACO selection ceiling | 72 | 185 | 185 |

MATH voting leaves **five** available wins in each upgraded order. It beats either single new proposer by itself. With the new pair first, the first usable numeric answer even beats voting by two questions. A reader could also recover answers on the 82 problems with no passing proposal.

On TACO, CPU 8140203 parsed at least one public example from 380 statements. The normalized inputs were disjoint from the held-out checks. The program runs used the isolated CPU guest. They included 42 crashes among 1,912 runs. Of those 1,912 programs, 107 passed the parsed examples but failed the held-out checks, and 24 showed the opposite pattern. These examples give an imperfect but useful signal. Their extraction was automatic.

If nothing passes the visible tests, take the first complete candidate by the same priority, then the first if none finishes. With anonymous display priority the tests raise upgraded mean accuracy from 26.30% to 44.14%, a gain of 17.84 points with paired 95% interval 15.23–20.44. They reduce the front-minus-back gap from 32.29 to 2.86 points. Prioritizing Phi-4 draws on generator identities and its already known advantage. This retrospective comparison rises from 147 to 170 correct with tests, leaving **15** available wins in each order. The anonymous reader does not get those identities. These are selection results, separate from the causal training intervention.

This changes the practical target. A smaller order gap alone would be unconvincing on either workload. The [secondary analysis](../../../src/v4/replay_outcomes.py) counts recoveries when no proposal passes, gains from having a better alternative, and losses against voting or public execution. It also separates exact copies from other correct outputs in the paired interaction. Correctness without a passing proposal is worth measuring even when a generated string cannot establish reasoning.

## Why the earlier screen stays closed

The [original enrollment](enrollment.json) produced 108 independent sole-passer problems against a minimum of 120. In the [mixed bank](replacement.json) the first Granite training draw cleared both support checks with 227 accepted MATH choices including 206 ties, and 70 accepted TACO choices including 54 ties. The shifted evaluation draw had just 24 and 45 sole-passer problems respectively, below 60 in both domains. Many shifted MATH lists had four passes. The original fresh screen and dependent localization, timing and intervention studies remain stopped. The replacement analysis asks a new question on the same development resources. It is not independent confirmation.

## Other evidence and its limits

- **Historical pilot.** [First pair](first-pairs.json). On the selected 139 GenSelect problems with several candidates, OLMo solved 85 with the sole pass first and 12 with it last under logged training. Reflecting passing texts in training changed these counts to 43 and 49. The difference between the two order gaps is 79/139, or 56.83 points. This is one paired seed, 162101, on a known high-effect subset. The split-versus-complement comparison still needs all four histories.
- **Program control.** In each of six first-seed Qwen histories the first displayed lookup function was reproduced on 768/768 presentations. For OLMo it was at least 762/768. Both original comprehension probes failed. The [second readout](first-pairs.json) shows only three predicted wrong values per 384 views in each order for both active-rival Qwen histories. These experiments do not support an account based on recognizing valid rivals.
- **Combining functions.** The [original strict pilot](splice-pilot.json) found a zero change in the specified splice frequency at index 6 in both families and stopped. The [execution diagnostic](splice-diagnostic.json) identified a length problem. Without extending or repairing outputs, 358/384 raw mixed-instruction replies from base Qwen ran correctly if capped text was accepted. Zero met the required termination rule. These results prompted a different task and a longer cap.
- **Free Python generation.** [Protocol](../../../prereg/v4_functional_transfer.md) · [First seed](composition-pilot.json). On 96 fresh table pairs in both orders with both mixed instructions, the correct function must use a different source on each side of an input boundary. Under the permissive prompt base Qwen solved 384/384 presentations. The paired histories with the late token credited under a target-first or target-last display solved 341 and 366, respectively. All 43 and 18 errors used Program 1 then Program 2 when asked for 2 then 1. Neither history made the converse error. No mixed response copied a whole program, failed execution or hit the cap. Only 63 and 79 of 96 groups passed all four mixed presentations, compared with 96 at baseline.
- **OLMo behaves differently.** On the same permissive prompt the base and both histories solved 165, 181 and 191 mixed presentations out of 384. They copied an entire function on 36, 86 and 33 of them. At most one of 96 pairs passed all four presentations for any model. The base fails the 60% requirement for interpreting a specific composition deficit. The restrictive prompt raised base performance to 364/384, while the two trained models scored 180 and 120.
- **Keep the Qwen counterevidence.** The permissive result goes against the initial forecast for this seed. The two trained histories solved only 52 and 74 of 384 whole-source instructions, versus 66 for base Qwen. With a restrictive syntax request, mixed scores fell to 90 and 4 with 294 and 380 invalid responses. Dependence on prompt and output format is substantial. The first seed motivated the design. The primary comparison is on three other paired fits, with the same generated training bank. Establish an effect on composition beyond general task failure before claiming that the late decision specifically changes how a writer combines information.

## How to shape the next draft

Open with the two voting rules that agree on every grade. Show how often Mistral actually changes which correct explanation it selects. Ask what the next model learned from the 572 changes that correctness cannot distinguish. The strongest version of this paper would trace those changes to failures on independent problems, predict when a better solver will help, and improve average accuracy over ordinary alternatives. Keep the original one-token intervention as the clean identification experiment. The teacher exchange changes the complete assignment of a reply to a display, so it cannot by itself establish token localization. Retain the inference-time demonstration result as a distinct route for transmission.

Make the teacher result the headline only if student transfer survives. If the effect is restricted to contrived orders or vanishes on full workloads, use the existing paper as the foundation and report where the extrapolation fails. A new blind review should wait for a materially different manuscript. No reserve data, publication scores or protected manuscript files changed in this checkpoint.

## Verification

Run `python3 tests/test_v4_replay_receipts.py` from the repository root to [check these tables](../../../tests/test_v4_replay_receipts.py) from the public aggregates. CPU jobs 8140232 and 8140233 verified the practical baseline selections against the frozen development panels and checked the decomposition and resampling with synthetic student outcomes. The full comparison waits for graded outputs from both students and all three paired seeds.
