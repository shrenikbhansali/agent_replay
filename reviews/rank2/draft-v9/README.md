# What can a leaderboard prove? · V9

[Restored V6](../../../paper/ranking-submission/paper.pdf) · [V9 manuscript](../../../paper/ranking-proof/paper.pdf) · [Code and evidence](../artifacts/draft-v9.zip) · [V6 strategy from Claude](../v6-advice/claude.md) · [V8 comparison](../draft-v8/README.md) · [Codex](codex.md) · [Claude](claude.md) · [Scientific follow-up](../practical-v9/README.md)

**Keep the exact V6 as the active baseline. I would develop V9 for submission.** It answers the most useful question from the previous Claude review and turns a negative result into an exact distinction between a correct prediction and a conclusion established by the evidence. There is still no demonstration of improved selection on new prompts.

| Draft | Codex overall | Claude overall | Codex soundness / excitement | Claude soundness / excitement |
|---|---:|---:|---:|---:|
| [V6](../../../paper/ranking-submission/paper.pdf) | [4](../draft-v6/codex.md) | [3.5](../draft-v6/claude.md) | 4.5 / 4.5 | 4 / 3 |
| [V7](../../../paper/ranking-edited/paper.pdf) | [4](../draft-v7/codex.md) | [3](../draft-v7/claude.md) | 4 / 4.5 | 4 / 2.5 |
| [V8](../../../paper/ranking-v6-theory/paper.pdf) | [4](../draft-v8/codex.md) | [3.5](../draft-v8/claude.md) | 4.5 / 4.5 | 4 / 3 |
| [V9](../../../paper/ranking-proof/paper.pdf) | [4](codex.md) | [3.5](claude.md) | 4.5 / 4.5 | 4 / 3 |

Scores are out of five. Codex gave V9 confidence and reproducibility 4, recommended conference acceptance and saw high oral potential. The review singled out the joint construction and the circular-order theorem. It identified preservation of the observed pass histogram as the empirical check most likely to change its assessment. The new check below preserves the histogram proportions, with replication allowed. The later blind review from Claude Opus 5.5 High gave 3.5 overall, with confidence and reproducibility 4. It recommended a poster and saw potential for 4 after a histogram audit and a clearer explanation of uncertainty. The two blind 4s target remains unmet. The two historical readers each rated V6 four during a different exercise.

**January 1 follow-up.** Both blind reviewers wanted the observed pass-count distribution considered without assuming a monotone mean grade profile. The [new audit and two independent scientific consultations](../practical-v9/README.md) answer that question and qualify the original count. The frozen V9 paper was unchanged. The 51 examples below are the earlier lower bound.

## Editorial judgment after reading the reviews

**The paper's strongest opening** is the GPQA puzzle. Put sixteen numbers in front of the audience and show exactly why they cannot determine the answer. Reveal the two later columns and establish the answer with a short calculation. Then ask what a leaderboard reader can deduce on the other tasks where an ordinary guess already works. This gives the proof in Section 4 a reason to exist.

**My assessment of the remaining weakness** is that V9 establishes a real information loss under a particular reporting rule, but it still cannot tell us how often it matters to a working evaluator. The real tables supply a useful application. The choice at three is provably ambiguous under the published rubric constraints, while a reported tie statistic settles the choice at five. Neither example establishes a changed action by the authors. The synthetic panels in the census can require very large replication. The 51 histogram examples strengthen the existence result, but none concerns a measured lead larger than the prompt band. I would make the practical recommendation modest and resist forecasting an oral or award from reader scores.

**What could change that judgment?** On fresh, prespecified tasks where top judges actually exchange places, compare the sign of the top gap under realistic disclosures including counts, a simple evenly spaced table and the designed table. Measure how often the ambiguity persists when a paired prompt band already distinguishes the leaders. To establish better decisions, separately show that a fixed rule for buying one more measurement or abstaining beats interpolation on held-out prompts at equal cost. This is a proposed test only. The experiments remain stopped.

## What changed after Claude read V6 and V8

The [editorial consultation on V6](../v6-advice/claude.md) recommended building an identification paper. The [blind V8 review](../draft-v8/claude.md) found that the reader still had to track too many kinds of reports. Its first question was whether interpolation ever chose a judge losing more than the prompt band. I checked this across the 16 archived panels. The answer was more decisive than expected. The two interpolation rules never missed a winner at any of the 515 omitted sizes.

**That finding makes the paper's distinction testable.** On how many occasions could the reader have deduced the answer from those same tables? V8 gave sufficient conditions for certification. Failure on its own left open the possibility that the bounds were too loose. V9 shows exactly what failure means when only the table, pass fraction and pool width are supplied. Page 1 distinguishes that question from those with fixed answers. Sections 4 and 6 give the proof and the count. They distinguish a strict winner from a decision guaranteed to lose at most 0.1 percentage point.

| Information available | Conclusion | Limit |
|---|---|---|
| Strict scores with fixed class counts, one pooled total per indexed balanced matching | Circular grade orders and aggregate complete wins. Among uniform best-of-K accuracies only K = 1 and 2 are universally determined. | Individual outcomes or score ties change the problem. |
| Fixed GPQA answers, tested scores and the first 16 rounded columns for all 13 judges, with additional summaries | Two possible completions give opposite winners at 32 by 2.246 points. The actual columns at 30 and 31 alone prove Athene wins by at least 0.256 points. | The archive contains the actual scores. The completion is hypothetical and precision matters. |
| Width, exact pass fraction, percentages at powers of two rounded to two decimals | Interpolation selected the unique archived winner at all 515 omissions. A strict winner follows in 251 cases. The other 264 allow an alternative winner. | Compatible panels can use different questions and more rows. Different omissions can require different alternatives. |
| The same reports with the archived pass-count proportions supplied as well | At least 51 of the 264 ambiguities survive, including at least 22 with more than a point at risk for every choice. | Additional check after freezing the PDF. These are lower bounds. Row multiplicities may change. |

### Why the separate bounds can be attained together

Suppose each judge has one feasible profile of mean grades by rank. Take cumulative sums and add a single uniform number between zero and one to all of them. Take floors and subtract consecutive results. Each difference is a binary grade with the required mean. The number of passes on a question is the same for every judge because they all have the same final sum. Give each judge a strict ranking of those common slots that realizes its binary pattern. Rational breakpoints yield a finite construction by clearing denominators.

Thus a reader who sees only that table cannot dismiss an extreme alternative by arguing that the judges must rank the same answers. This also explains why the stronger GPQA example still matters. There the actual number of rows, answer identities, pass counts and tested scores all stay fixed.

For 183 of the 515 choices, every deterministic choice can lose more than a point on some compatible panel. On the same 242 omissions in the eleven panels of width 32, changing the five reported columns cuts that count from 74 to 21. These are worst-case losses. Actual interpolation losses were zero on the powers-of-two audit. Across the same 242 choices the number of strict certificates rises from 138 to 193. Only 2 and 15 respectively also guarantee a lead above the archived simultaneous prompt band.

The simpler baseline matters. On the four panels with all three archived layouts, even spacing yields 70 strict certificates on the shared 80 omissions, close to Design's 75. Requiring that the minimum lead exceed the paired prompt band favors Even by 34 to 15. The [grids were specified before the masked tests](../../../prereg/rank2_generators.md). The common-omission analysis is retrospective. Worst-case accuracy reconstruction and proving a particular winner are different objectives.

## Additional checks prompted by the reviews

These checks use the saved profiles, interval endpoints and printed columns. They were outside the scored manuscript and its review inputs.

**Is the alternative actually a strict winner?** [A separate check](shared.py) verifies a strict alternative for each of the 264 cases after moving endpoint witnesses a small rational distance toward the observed profiles to respect ties-to-even rounding. For IFEval at 25, the 7B judge really leads its 20B counterpart by 0.88 points. A common synthetic panel, with at most 802 weighted row types, supports both the original aggregate profiles and different rankings where 20B leads 7B by 7.13896 points. All 13 judges retain their printed columns and pass rate. The 802 counts weighted types before clearing denominators, not equally weighted evaluation questions.

**How many predictions required a change of leader?** [The count from the displayed values](fixed.py) is 79 out of 515 if the alternative is always choosing the leader at two. They comprise 53 GaoKao and 26 IFEval cases. Only seven omissions lie between two displayed columns with disjoint sets of leaders. At 31 omissions at least one bracketing column has a tie at the top. Treating all 515 as difficult independent decisions would exaggerate the evidence.

**How much survives a pass-count histogram?** [The histogram check](histogram.py) uses Appendix J without a monotonicity assumption. Let c at rank i be the observed fraction of questions with at least i passes. Permuting c amounts to applying the same permutation to each question's sorted binary grades. By majorization, a profile is a mixture of such permutations if it has the right sum and its largest r entries sum to no more than the first r entries of c for every r. Use a common pass count per question and mix each judge's permutations independently. Rational weights allow finite replication.

For each archived endpoint move from the observed profile toward that endpoint. The sum of the largest r coordinates is convex, so each archived slack and endpoint excess gives a sufficient admissible step. Check the resulting profile against every prefix inequality directly. Use an interior step for rounding. For each possible choice compare its low value to the best competing high value on these feasible profiles. This is an existence check using the existing proof files. It cannot classify the other cases.

| Panel | Alternatives proved with pass-count proportions fixed | Cases where any choice risks more than 1 pp |
|---|---:|---:|
| MATH extra | 1 | 0 |
| OlympiadBench | 13 | 0 |
| PPE GPQA | 13 | 11 |
| PPE IFEval | 24 | 11 |
| **Total** | **51** | **22** |

None of the 51 has an observed winning margin above the simultaneous prompt band. We still lack evidence that a mistaken selection on new prompts could be prevented. The [later exact audit](../practical-v9/note.pdf) supersedes these lower bounds. It establishes 138 ambiguities and 80 cases risking more than one point under replication, with all 138 measured leads inside the band. Counting alternatives at the original number of questions remains open.

**Corrections for the next submitted copy.** Appendix E should explicitly say that a WMT22 translation passes exactly when its [MQM segment score is zero](../../../rank2/opponent.py#L82-L84). The two rubric examples at three are synthetic panels matching published summaries. Replace the phrase “on these prompts” there with “under these published constraints.” The general minimax guarantee takes the worst case over reports with the pass rate revealed. The sharp conditional guarantee in Section 4.2 applies to one particular report. V9 retains the shared tie priority correction to Appendix D of V6.

## Verification and review record

The packets for both providers used the [same instructions](ROLE.md) as V6. The [review request](REQUEST.md) includes all 25 pages as text, the V8 supplements and additional code for the new results, plus grid verification code and an aggregate receipt. Both packets included the eight rendered main pages. Neither included prior scores or advice. The [first](claude-1.json) and [second](claude-2.json) Claude processes exited without returning output. The [third attempt](claude-3.json) kept the identical role, model, request, images and input hashes. Its process ended with status 143 before returning any review. The cause of termination is unknown. The first three receipts end at sent. On January 1 the [fourth call](claude-4.json) returned the only Claude review, using the identical model, effort, role, text, eight images and standard input. The later consultation was a separate session with its own request and no score. A single read per model is insufficient to estimate how much an edit causes scores to move.

Both reviewers inspected the supplied contents without executing code. The [anonymous verification archive](../artifacts/draft-v9.zip) includes the exact PDF, complete finite grid proofs, aggregate census files and rational endpoint witnesses. In an isolated extraction I checked the file hashes, 27 tests, masked table certificates, translation results, four GPQA replays on pinned source inputs, grid optima and uniqueness, the published examples, 12,906 endpoints and the manuscript display audit. Prompt bootstrap bands are checked as saved estimates. No new benchmark runs or model inference on the evaluation datasets were performed.

Use `bash rank2/verify_proof.sh` from the extracted archive for one offline replay. Supply the path to an existing pinned PPE directory as an optional argument for the four additional checks. The following checks are for the editorial record and run from the repository root.

~~~bash
python3 -B reviews/rank2/draft-v9/verify.py
python3 -B reviews/rank2/draft-v9/fixed.py
python3 -B reviews/rank2/draft-v9/shared.py
python3 -B reviews/rank2/draft-v9/histogram.py
~~~

The [frozen version record](VERSION.md) identifies the paper used for both reviews. The V9 PDF SHA-256 is `e7d449e04fc0ecef2922aa55918269299420291299be719f0049203b83d98933`. The complete verification ZIP SHA-256 is `f9b524a5419ac1fbb66056184922851842794cba325a186c8dfb8e48d497fe7e`.
