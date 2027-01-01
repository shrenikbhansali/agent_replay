# V10b · When Does a Best-of-K Leaderboard Determine the Winner?

[Scored paper](../../../paper/ranking-disclosure-fixed/paper.pdf) · [Reproduction archive](../artifacts/draft-v10b.zip) · [First V10](../draft-v10/README.md) · [Writing consultations](../writing-v10/README.md)

**I would use V10b for the next submission decision.** The paper now contains a verifiable counterexample on the original rows under the very report used for its principal counts. It also tells the reader how strongly the uncertainty comparison depends on the choice of threshold. The two new results improve the evidence. Neither raised Claude's recommendation.

| Blind first read | Claude overall | Claude soundness / excitement | Codex overall | Codex soundness / excitement |
|---|---:|---:|---:|---:|
| [V9](../../../paper/ranking-proof/paper.pdf) | [3.5](../draft-v9/claude.md) | 4 / 3 | [4](../draft-v9/codex.md) | 4.5 / 4.5 |
| [V10](../../../paper/ranking-disclosure/paper.pdf) | [3.5](../draft-v10/claude.md) | 4 / 3 | [4](../draft-v10/codex.md) | 4.5 / 4 |
| [V10b](../../../paper/ranking-disclosure-fixed/paper.pdf) | [3.5](claude.md) | 4 / 3 | [4](codex.md) | 4.5 / 4 |

Confidence and reproducibility were 4 from both readers in all three rounds. These are individual simulated reviews on a five-point scale. The scores agree on conference-level technical quality more than on the significance of the result. They do not establish acceptance or presentation format.

**Claude's judgment carries extra weight here.** Claude verified the hand certificates and found the theory clean. It favored a poster and gave 4 as conditional potential only. The principal objection remains decision relevance. None of the observed interpolation choices would change. The sixteen short reports are reconstructed from existing datasets, and many alternative profiles are much less regular than those observed. Claude also found the presentation dense. Its most useful suggestion is to make the reader's task explicit, label synthetic disclosures and replication in the table itself, and separate sampling uncertainty from the deterministic audit.

**Codex** endorsed acceptance and saw strong oral potential in the GPQA contrast, the IFEval example and the coverage calculation. It would prioritize closing the wide 8–138 interval on original-row ambiguity and explaining why interpolation has so few genuine transitions to predict.

**My assessment.** The strongest claim is that missing columns can permit an actual reversal of order under very specific fixed-score constraints, while a reader can sometimes prove the ordering from one shared statistic. The paper should never imply that 138 decisions are fragile in practice. I would make the main figure label its gray cells as possible under replication, reserve a separate mark for the eight original-row reversals and say explicitly that coverage counts evaluation rows, which can repeat a prompt. The sharp M7 value assumes coverage. The earlier published wording audit is a sufficient check for 22 signs. It makes no completeness claim. The pairing remark needs the common class-count or separate-group qualification in Appendix D. These are editorial recommendations outside the scored PDF.

## Why this version is separate

The [first V10](../draft-v10/README.md) addressed the two [writing consultations](../writing-v10/README.md). It introduced the coverage theorem and exact counts. Both first readers still wanted evidence at the original sample size and a closer look at prompt uncertainty. V10b changes the scientific content in both respects. It retains eight pages of main text, removes the earlier appendix about choosing systems under a call budget and adds a disclosure comparison and proofs in Appendix N. The two versions are individually frozen. Each received one completed review per model. Both models used the [same role](ROLE.md) and fresh sessions with identical [input](REQUEST.md) within each round. Neither scoring session saw earlier scores or writing advice.

## What changed scientifically

**The winner can change even with the actual graded answers and tested scores fixed.** On IFEval, at 25, InternLM2-7B leads InternLM2-20B by 0.877 points. In a second assignment, 20B leads by 0.307 points. This one assignment flips the overall winner at every size from 23 through 30. It retains all 510 rows, the per-row score multisets, all ties, each row's top answer, every tested score, all 65 displayed accuracies and the exact pass rate. This answers the original-size question for the same powers-of-two report used in the census. Both interpolators would make eight mistakes on that alternative. They made zero on the observed data.

A [source verifier](../../../paper/ranking-disclosure-fixed/fixed.py) constructs 185 within-row exchanges per affected judge using integral flow. No other judge changes. The example proves that 8 to 138 decisions can remain ambiguous with original grades fixed. It gives no estimate of how often trained judges would actually change. All 20 newly covered above-band comparisons on M1 and M7 necessarily keep their winner if the actual grades are held fixed, since the grades determine coverage.

**Independent scope check outside the scored manuscript.** The swaps move 370 of 16,320 scores for each affected judge, or 2.27%. They touch 185 of 510 rows for each. The altered profiles fluctuate more across adjacent ranks. Total upward variation is 0.373 and 0.404 versus a range of 0.133–0.273 for the thirteen observed profiles. The construction leaves an important realism objection open. [Check this comparison](scope.py).

**The uncertainty threshold matters.** We replayed the same 4,096 paired bootstrap draws per panel from saved scores and seeds. All sixteen original simultaneous widths matched. We then read off the pointwise width for the observed winner and runner-up at each omitted size.

| Threshold and question | Short table | With coverage | With full histogram |
|---|---:|---:|---:|
| Strict winners among all 515 omissions | 251 | 316 | 377 |
| Signs established among the 58 above the panel-wide band | 38 | 58 | 58 |
| Guaranteed lead exceeds that band | 2 | 8 | 15 |
| Signs established among 277 above their pointwise width | 187 | 220 | 247 |
| Guaranteed lead exceeds that width | 74 | 97 | 128 |

The pointwise comparison uses a pair selected on the data. It describes scale and carries no protection for that selection. It cannot establish a population winner over every rival. Neither yardstick changes the number of fixed-panel certificates. On the observed answers, asking for the missing column whenever interpolation was uncertified would change zero choices. Practical benefits on fresh questions remain unestablished.

**The seven transitions.** A [separate breakdown](transitions.py) addresses the Codex question about neighboring leaders. The only omissions with disjoint sets of leaders at the endpoints were sizes 5, 6 and 7 on GaoKao and 3, 5, 6 and 7 on IFEval. Nearest-column prediction missed GaoKao at 7 and IFEval at 3 and 7. The three actual margins were 0.091, 0.099 and 0.064 pp. The linear interpolant got the signs right. The [output](replay.txt) records all seven comparisons.

## Reproduction

[Version and hashes](VERSION.md) · [Selected output of the clean replay](replay.txt) · [Source files](../../../paper/ranking-disclosure-fixed)

The reviewers could inspect selected code, the eight main pages as images and the full extracted manuscript. We verified the anonymous archive ourselves, including the source-level checks using the pinned data. The release contains aggregate evidence and certificates. Replaying the original bootstrap draws requires the original panel caches.

From the repository root, run the following with the existing PPE cache. Without those files, omit the argument to the final command to run all offline checks.

~~~bash
python3 -B reviews/rank2/draft-v10b/verify.py
python3 -B reviews/rank2/draft-v10b/scope.py
work=$(mktemp -d)
unzip -q reviews/rank2/artifacts/draft-v10b.zip -d "$work"
ppe=$(realpath .bench/oral/ppe)
(cd "$work" && bash rank2/verify_disclosure.sh "$ppe")
~~~
