# A theory paper built from V6 · V8

[Active V6 PDF](../../../paper/ranking-submission/paper.pdf) · [V8 candidate](../../../paper/ranking-v6-theory/paper.pdf) · [Claude's strategy for V6](../v6-advice/claude.md) · [Frozen version](VERSION.md) · [Blind Codex review](codex.md) · [Blind Claude review](claude.md) · [Anonymous package](../artifacts/draft-v8.zip)

**Both blind reviews match V6 on all five numeric dimensions.** The extra theory strengthened the paper's claims without resolving Claude's main concern about significance. V6 remains the active baseline. Both historical comparisons gave V6 a 4 overall, a different exercise from standalone scoring.

| Version | Reviewer | Overall | Soundness | Excitement | Confidence | Reproducibility | Oral potential |
|---|---|---:|---:|---:|---:|---:|---|
| V6 | [Codex](../draft-v6/codex.md) | 4 | 4.5 | 4.5 | 4 | 4 | High |
| V7 | [Codex](../draft-v7/codex.md) | 4 | 4 | 4.5 | 4 | 4 | High |
| V8 | [Codex](codex.md) | 4 | 4.5 | 4.5 | 4 | 4 | High |
| V6 | [Claude](../draft-v6/claude.md) | 3.5 | 4 | 3 | 4 | 4 | Modest |
| V7 | [Claude](../draft-v7/claude.md) | 3 | 4 | 2.5 | 4 | 4 | Limited |
| V8 | [Claude](claude.md) | 3.5 | 4 | 3 | 4 | 4 | Modest |

All scores are out of five. Codex sees a conference paper with a memorable talk and potential for award consideration after further checks. Claude judges it borderline conference, with a possible 4 after a clearer explanation of the different reports and a realistic case where certification changes a choice. Those conditional assessments are separate from the scores above.

## What Claude wanted from V6

[Claude's editorial advice](../v6-advice/claude.md) calls for a major revision organized around one question. **What can the reader of a leaderboard prove about selection on those same answers?** A practical claim that changing tables makes users choose better models would need evidence the masked trials did not supply. In those trials interpolation already picked a winner every time. The translation replication did not certify a single omitted choice. These results stay in the paper.

I would open the talk with the following puzzle. All 13 judges agree with their own printed results through 16 candidates in two possible completions of the same GPQA scores. The winner at 32 flips by 2.246 percentage points in either direction. Now give the audience just the two columns at 30 and 31 from the archive. A subtraction and an error bound prove that Athene wins by at least 0.256 points. The paper explains why the first 16 can leave the question open and why the last two can settle it. The archive itself contains all scores. The reversals are hypothetical and depend on reporting precision.

### Three changes in the scored candidate

1. **What is lost when a pairwise benchmark reports totals?** Under strict scores and fixed mixed grade counts, every indexed balanced matching total pooled across rows determines the circular order of grades and the aggregate complete win count. Among uniform best-of-K accuracies only the first two are universally determined. V8 strengthens this characterization to allow disclosure of the two pooled score multisets by grade. Pairwise benchmark weights can differ from best-of-two weights, so I declined the suggested title equating the two.
2. **Would publishing every question's subtotal fix it?** The [new construction](../../../paper/ranking-v6-theory/patterns.py) works even if each question reports its own total for every perfect matching. With equal numbers of passes and failures and the two pooled score multisets fixed, a single such report can allow every nonempty subset of questions to be solved at full budget. This is the maximum possible number of subsets because the grade of the largest reported score fixes at least one outcome somewhere. The synthetic 16-question example allows either judge to win by 15/16 at full budget. It gives no estimate of prevalence.
3. **What would suffice instead?** Section 4 derives the general finite-difference remainder suggested by Claude. An extrapolation from the preceding m columns has error bounded by 1/binom(T,m) plus (2^m − 1) times the rounding error, in accuracy units. For 32 answers and two decimals in percent the bound falls from 0.217 to 0.056 points with a third column, then rises to 0.078 with a fourth in this formula. The paper also states the synthetic worst-case loss above 7.7 points at budget 50 even with all indexed pooled pair totals and powers of two through 64.

V8 preserves the verified 6.91% result and corrects V6 Appendix D to describe a shared random tie order. I did not use the suggested GPQA sign-test calculation. An aggregate 3.5-row difference does not determine the discordant outcomes, tied contributions or dependence between rows sharing a prompt.

## Does missing information matter relative to prompt uncertainty?

Section 6.2 uses saved data. For each panel, let **g** be the measured gap from the best judge to the runner-up, **b** the saved simultaneous paired 95% bootstrap half-width across judges and budgets, and **l** the best judge's lower bound minus the largest rival upper bound from the short report. The tests answer different questions.

- **g > b** means the full-data gap clears that panel's estimated prompt uncertainty.
- **l > 0** certifies the winner on the evaluated answers. A failed check may reflect conservative separate bounds. It does not prove that an alternative winner exists.
- **l > b** also clears the prompt uncertainty allowance, given the additional band and its assumptions. This is a sufficient check. It does not validate performance on another distribution.

For 16 panels, 58 of 515 budgets omitted by powers of two had g > b. Of these, 20 failed the strict certificate, all on two MATH panels at sizes 20–29. Conversely, 213 certified winners had g at or below b.

For all eleven panels with 32 slots, compare the same 22 budgets omitted by both layouts. Both tables receive the exact pass rate and five percentages rounded to two decimals.

| Test | Powers of two | Designed grid |
|---|---:|---:|
| Strict winner on the evaluated answers | 138/242 | 193/242 |
| Strict winner among measured leads above the band | 33/51 | 51/51 |
| Guaranteed lead clears the band | 2/242 | 15/242 |

Of the 18 recovered above-band cases, seven also cleared the stronger test. Of 55 net additional strict certificates, 37 concern gaps within the band. All 15 stronger certificates occur on M1, M7 and L-G. These are overlapping budgets, and the analysis is retrospective.

## Two checks outside the scored PDF

**How sensitive is the result to which comparisons we count?** Claude proposed testing all judge pairs. The [saved-data calculation](../v6-advice/pairs.py) finds that powers of two leave the sign uncertified in 63 of 3,820 above-band pairwise gaps across all 16 panels. On the common omissions in the 11 panels the rate is 49/2,729 (1.8%), compared with 18/51 (35.3%) for the top two. Design leaves zero of these above-band pairs unresolved. The comparison mixes different panels. Restricting the all-pairs count to the only three panels with a measured top gap above the band gives 36/135 (26.7%). Avoid attributing the entire difference to proximity to first place. These are separate per-judge bounds and saved band widths. They do not implement Claude's proposed fresh, joint-interval study.

**Would simpler spacing do as well?** Codex requested a common comparison with evenly spaced columns. [Rechecking the archived bounds](spacing.py) permits this for the four Table 2 panels. Each has 20 budgets absent from all three layouts. Powers uses 2, 4, 8, 16, 32. Even uses 2, 10, 17, 24, 32. Design uses 2, 5, 10, 20, 30. Counts here require a strict winner, a different criterion from Table 2's 0.1-point tolerance.

| Panel | Powers | Even | Design | Design gains/losses vs Powers | Design gains/losses vs Even |
|---|---:|---:|---:|---:|---:|
| M1 | 11 | 17 | 18 | 8/1 | 1/0 |
| M7 | 11 | 17 | 18 | 8/1 | 1/0 |
| L-G | 20 | 19 | 20 | 0/0 | 1/0 |
| L-M | 12 | 17 | 19 | 8/1 | 2/0 |
| **Total** | **54** | **70** | **75** | **24/3** | **5/0** |
| Strict winners among 45 measured gaps above the band | 29 | 45 | 45 | | |
| Guaranteed lead clears the band | 2 | 34 | 15 | | |

**Text I would add before submission**

> On the four panels with all three reports, we compared the 20 sizes per panel absent from all three. Powers of two, even spacing and the minimax design certified 54, 70 and 75 strict winners out of 80. Both alternatives certified all 45 winners whose measured lead exceeded the paired prompt band. Even spacing more often guaranteed a lead above that band (34 versus 15). The minimax design optimizes worst-case accuracy reconstruction. Which layout best supports a particular comparison also depends on the gaps between judges.

This finding changes the practical recommendation. Print the target budget when known. For reuse, release grade by rank, the tie rule and paired prompt uncertainty. If space limits the report, choose the layout for the stated objective. Even spacing recovered most of the gain here. The finite worst-case theorem remains useful when the goal is accuracy reconstruction at an unknown budget.

## What would still move the skeptical reader?

[Claude's first question](claude.md) asks whether interpolation ever lost more than the prompt band. The [retrospective answer](interpolation.py) is no. On all 515 omitted sizes in the 16-panel census, both linear and log-linear interpolation from rounded powers of two selected a winner. This calculation expands the earlier four-panel check and follows the review. It makes a broad claim of selection gains even less plausible.

The equally spaced baseline [was fixed before the masked tests](../../../prereg/rank2_generators.md). The original primary measure was within 0.1 pp on all 31 budgets. The three-way comparison on common omissions above is retrospective. The archived auditor's deterministic minimax candidate and alphabetical tie rule implement the original protocol. Interpolation as an uncertified fallback is a later recommendation. A user should be able to tell these apart.

**Immediate editorial priorities.** Map each type of report to what can be proved, distinguish strict wins from approximate guarantees, state the assumptions for joint feasibility explicitly, and give the simplest layout equal space. Keep the evidence on extreme swaps separate from plausible model updates. The archived GPQA scores already disclose the answer. The two published tables motivate the audit. We cannot infer what their authors actually decided.

**One future test, if authorized.** Before accessing results, fix at least two independent task families where earlier work suggests judges exchange places. Include simple even spacing, powers of two, and the designed layout at identical precision and cost. Estimate paired uncertainty within panel, apply the joint constraints available to a reader, and count unresolved signs among leads clearing the band, separately for each family. Claude proposed 10% unresolved in each family with improvement from redesign as evidence of relevance and below 1% in both as weak stakes. These are proposed thresholds. The existing retrospective counts cannot test them. A claim about better decisions on new prompts would additionally require measuring actual loss against interpolation on held-out prompts. No such study is queued.

## Review and verification record

Codex and Claude received the same [role](ROLE.md) as V6 and the full [request](REQUEST.md) with all 24 pages as text, eight main-page images, the earlier supplemental material and two additional scripts. Neither blind reviewer saw the other review, the earlier ratings or the strategy exchange. Claude Opus 5.5 High gave [editorial advice](../v6-advice/claude.md) on V6 in a separate session. The first V8 Claude scoring process ended without a response. Its [receipt](claude-1.json) remains at sent. The [recovery](claude-2.json) used identical inputs. Each provider returned one score. One review per model cannot establish that a half-point change was caused by a particular edit.

The reviewers inspected excerpts. They did not run the [verification package](../artifacts/draft-v8.zip). In an isolated extraction I checked the file hashes, 27 tests, four GPQA checks on the pinned archives, 15 translation reports, five grid optima including uniqueness, 94 rounded-table audits, both published-table examples, the synthetic construction and 47 manuscript rows. [The paired-gap checker](../../../rank2/check_gaps.py) verifies 12,906 rational endpoints from archived aggregate rank means. The bootstrap widths are saved estimates. This check does not rerun a bootstrap or validate its coverage.

To verify these additions from the repository root with Python 3.10 or newer and pdftotext, run

~~~bash
python3 -B reviews/rank2/draft-v8/verify.py
python3 -B reviews/rank2/v6-advice/pairs.py
python3 -B reviews/rank2/draft-v8/spacing.py
python3 -B -m rank2.check_gaps
~~~

The last command is also available in the anonymous archive. The first three check the editorial record outside the manuscript. No new experimental jobs, model evaluations or benchmark collection were started.
