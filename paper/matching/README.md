# Same Expected Scores, Different Winners

[Research draft](matching.pdf) · [Input and exhibit digests](evidence.json) · [Review decisions](../../reviews/v4/DECISIONS.md) · [Earlier draft before review](https://github.com/shrenikbhansali/agent_replay/blob/e376c19/paper/matching/matching.pdf)

**Working revision of 28 December.** This version asks how often a model can finish first when every row of a test has exactly the same distribution under all the sampling procedures. It includes the first complete PPE experiments, the mathematical argument and the audit. Multiple-choice replication, a small-budget check and further tests of the finite sufficient condition are in progress. The original score-aware ranking and adaptive-renewal results are separate appendix studies.

## Where to start

Use the [anonymous numeric package](scope.zip) to check the headline result, including every step from integer scores through the two branches and the file check. The [guide](../../demo/matching/SCOPE.md) includes a two-model worked example. The three principal claims have different input requirements.

| Claim | Evidence | Reproduction |
|---|---|---|
| A fixed two-thirds rule makes the GPQA runner-up strictly first about 65% of the time | [Branch arithmetic](../../results/v4/matching/coin/audit.json), [second calculation](../../results/v4/matching/coin/public.json) and [independent draws](../../results/v4/matching/coin/independent.json) | [Instructions including the alternative public parser](../../demo/matching/SCOPE.md) |
| The maximum over all couplings is 83.6856%. Every optimal law wins by one decision against the leader and loses by at least 325. | [All 31 certificates](../../results/v4/matching/feedback/winner_check.json), [equality](../../results/v4/matching/feedback/winner_equality.json) and [prompt grouping](../../results/v4/matching/feedback/prompt.json) | [Anonymous certificates](winners.zip) and [public-data commands](../../demo/matching/WINNER.md) |
| Four-row independence keeps the mean leader in strict first with probability above 98% in nine of ten PPE panels | [Moment bounds](../../results/v4/matching/coin/limited.json) and [the separate file check](../../results/v4/matching/coin/applied.json) | [Sampler and procedure](../../demo/matching/limited_draw.py) and [single-file diagnostic](../../demo/matching/design_check.py) |

The main schedules are stress tests with deliberate access to grades. They do not describe PPE's historical randomization. The ten primary panels reuse questions, and repeated variants are sensitivity checks. The [plans for the coin](../../prereg/v4_single_switch.md), [limited independence](../../prereg/v4_limited_draw.md) and [finite theory](../../prereg/v4_rounding.md) distinguish what was known at each stage.

## Earlier results retained in the appendices

**Earlier scope.** One supplemental PPE accuracy test on 13 original scalar models, an extension to three Skywork classifiers, and RM-Bench controls. A fixed-exposure test can put those 13 in any order on GPQA with a sharp five-point lead. A different certificate holds empirical committee difficulty fixed across all requested rankings. Optimizing an assignment can say very little about the probability of obtaining a reversal when the evaluator lacks scores. We give both results.

A [follow-up](../../prereg/v4_swap.md) compares six frozen judges on 660,396 distinct inputs. Our prediction failed. Giving each response a new opponent on the second pass makes the two benchmark averages noisier in every paired judge comparison. The residual covariance across orientations explains why. On the RM-Bench safety subset alone, all 15 signs reverse.

In a separate [calibration experiment](../../prereg/v4_incumbents.md) the scores of all 13 reference models match the released totals exactly. On both GPQA and IFEval every order of the six joint judges remains possible. Keeping the released per-row score vectors instead forces Qwen3-14B to win. [Both guaranteed margins](../../prereg/v4_joint_margins.md) have exact lower and upper certificates. The awards of individual points depend on the recorded numerical implementation. A prospective [replay](../../prereg/v4_judge_repeat.md) evaluates what survives remeasurement.

The [numerical replay](../../results/v4/matching/swap/repeat/repeat.json) kept the requested winner on all 720 GPQA tests designed for the largest first gap. It preserved 13 whole orders. Protect all adjacent gaps and all 720 orders survived. A [new instruction](../../results/v4/matching/swap/repeat/instruction.json) kept just four such orders. The [choice of opponents before scoring two new judges](../../prereg/v4_committee.md) gave no reversal. With the 13 scores fixed, the largest shift, 0.732 pp, was equaled or exceeded in [109 of 199 matched sets](../../results/v4/matching/swap/committee/scores/comparison.json). Gemma's A/B tokens were highest on only 13.1% of GPQA displays.

Two additional files supply [the random-assignment comparison](../../results/v4/matching/checks_uniform.json) for all four judge panels and [paired simulation errors](../../results/v4/matching/checks_redraw.json). All quantities are conditional on the measured scores. The [new prior-only update study](../../prereg/v4_refresh.md) is separate from this revision.

## Check GPQA independently

[Download the anonymous supplement](supplement.zip) and follow its README. The [two-command guide](../../demo/matching/GPQA.md) also works from the demonstration source directory. To regenerate the ZIP from this paper directory run `python3 ../../demo/matching/pack_gpqa.py supplement.zip`. The scalar GPQA construction and uniform strict-reversal calculation are reproducible directly from public data. `python3 audit_joint.py --negative` independently checks 2,880 sets of aggregate scores and the arithmetic of four sharp bounds. That pass assumes the group counts and maxima. Regenerating them requires the underlying grids. We separately enumerated the legal choices against the original private grids, then used the extracted archive's `find_joint.py` to [recover all 2,880 margins again](../../results/v4/matching/swap/incumbents/reconstruction.json) from those grids without any of our earlier choices. A different numerical grid can give different results.

## When an earlier model helps set the test

[One bit per row](../../prereg/v4_one_bit_law.md) · [Scalar proof and exceptions](../../prereg/v4_scalar_feedback.md) · [Delete or keep the pair](../../prereg/v4_guarded_refresh.md) · [Replication plans](../../prereg/v4_guarded_verification.md) · [All result cards](../../results/v4/matching/feedback/)

The sampling calculation starts with a random old test. Selecting on a model's own decision affects its score far more than that of a challenger on average. The simple repair of dropping the queried position reverses the effect. Keeping that pair fixed and drawing conditionally preserves the law of all model scores. An alternative can change even more opponents than an independent redraw under that guarantee. These are designed sampling rules. There is no claim of adaptive collection by PPE.

[Download the feedback supplement](feedback.zip) and use the [CPU guide](../../demo/matching/FEEDBACK.md) to reconstruct the public tables, integer probabilities, changed signs and update policies. Two programs independently check the transitions. From this directory, `python3 ../../demo/matching/pack_feedback.py feedback.zip` rebuilds this archive. On a separate [old-file experiment](../../prereg/v4_refresh_replication.md) we fix the actual released opponents. The random-start guarantees do not apply to that test.

The [monotone trigger result](../../prereg/v4_monotone_refresh.md) covers all five cutoffs and all their nonnegative combinations. A [second implementation](../../prereg/v4_monotone_check.md) verifies those bounds and repeated decisions using six states per incumbent. [Random initial test](../../results/v4/matching/feedback/monotone.json) · [Fixed initial test](../../results/v4/matching/feedback/monotone_check.json). Exact arithmetic gives the same probabilities on two CPU families. Floating-point summaries of dispersion and counts of edits can differ in the last decimal places.

## Build from aggregate records

From this directory run the following.

~~~bash
bash make.sh check
bash make.sh review
~~~

The last command checks the line-numbered review build in `build/review/matching.pdf` while keeping the tracked preprint intact.

This checks the arithmetic and digests, regenerates exhibits in memory, compares the bytes to the committed copies, builds the paper, rejects LaTeX or bibliography warnings and text overflow, and checks the position of the main sections. For a fresh set of local artifacts use `bash make.sh all`. For just the already prepared PDF inputs use `bash make.sh pdf`. Use Python 3.10+, NumPy and Matplotlib. Different versions, font availability or renderers can change PDF bytes. `python3 audit.py` independently checks the aggregate records with the Python standard library.

The typesetting dependencies are pdfLaTeX, BibTeX, the ACL style files, Times fonts, microtype and Poppler. `ACL_DIR` can point to a local ACL style distribution. The project's optional TinyTeX tree is placed first on the search path if available. No GPU or raw model scores are needed for the build.

## Evidence map

| Question | Protocol | Complete checks |
|---|---|---|
| Can any two models switch? What happens by chance? | [Original design](../../prereg/v4_ppe_matching.md) | [PPE](../../results/v4/matching/ppe.json) |
| Can a single model beat the whole field? | [Winners](../../prereg/v4_champion.md) | [Integer bounds](../../results/v4/matching/champions/check.json) |
| Can all ranks be requested together? | [Orders](../../prereg/v4_rank_space.md) and [margins](../../prereg/v4_rank_margin.md) | [Orders](../../results/v4/matching/orders/check.json), [spacing](../../results/v4/matching/margins/check.json) and [sharp lead](../../results/v4/matching/bands/check.json) |
| What if empirical difficulty is held fixed? | [Committee](../../prereg/v4_difficulty.md) | [Released totals](../../results/v4/matching/difficulty/check.json) and [common totals](../../results/v4/matching/exchanges/check.json) |
| Does an assignment transfer? | [Other models](../../prereg/v4_ppe_transfer.md) and [additional releases](../../prereg/v4_style_matching.md) | [Task holdouts](../../results/v4/matching/transfer.json), [frozen tests](../../results/v4/matching/external/witnesses.json) and [RM-Bench](../../results/v4/matching/external/style.json) |
| How should a new sample be measured? | [Variance](../../prereg/v4_pair_variance.md) and [second pass](../../prereg/v4_swap.md) | [Fresh draws](../../results/v4/matching/variance.json) and [two passes](../../results/v4/matching/swap/scalar.json) |

[Joint comparisons](../../results/v4/matching/swap/joint.json) · [Winner bounds](../../results/v4/matching/swap/leaders.json) · [Exact score constraints](../../results/v4/matching/swap/incumbents/) · [All 2,880 reconstructions](../../results/v4/matching/swap/incumbents/margins/)

The protocols record when earlier results were available. A finite, checked proof needs no estimate of sampling uncertainty. Probability statements require a specified randomization, and generalization to different models or user tasks is an empirical question.
