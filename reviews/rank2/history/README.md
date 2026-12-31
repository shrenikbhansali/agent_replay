# Paper 2 across ten manuscripts

31 December 2026 · [Active baseline I (V6)](../../../paper/ranking-submission/paper.pdf) · [Archived V7 edit](../../../paper/ranking-edited/paper.pdf) · [Edited verification archive](../artifacts/edited.zip) · [Evidence and earlier trials](../../../PAPER_2_DRAFT_COMPARISON.md)

**Both independent readers chose I if they had to submit an existing draft. Both recommended a tighter version of I with editorial freedom.** The paper now answers a more general question than the original and has a result that readers can check by hand. Its blind scores match the best earlier pair. The case for better real-world decisions remains limited.

## How I (v6) scored

| Review of I alone | Overall | Soundness | Excitement | Confidence | Reproducibility | Oral potential |
|---|---:|---:|---:|---:|---:|---|
| [Codex](../draft-v6/codex.md) | 4 | 4.5 | 4.5 | 4 | 4 | High |
| [Claude](../draft-v6/claude.md) | 3.5 | 4 | 3 | 4 | 4 | Modest |

All ratings are out of five. **The goal of two independent blind 4s remains open.** The increase from H comes from Claude, up half a point overall and in excitement. Both readers checked the two-column arithmetic. The remaining split concerns how much it matters to *prove* a choice when interpolation already picked the same winner. Neither comparative reader recommended an award. These are simulated reviews. They cannot predict an ACL decision.

## How the drafts compare

A blind score is the first independent assessment of that draft. A comparative score is a fresh assessment with access to the whole sequence, without seeing earlier reviews. The historical comparison is more informative about relative preference. Only the blind scores count toward the target. Each cell in the two blind columns links to its original review. The comparative columns come from [Codex's full report](codex.md) and [Claude's full report](claude.md).

| Paper | Blind Codex | Blind Claude | Comparative Codex | Comparative Claude | Main change |
|---|---:|---:|---:|---:|---|
| [A · Every Ranking, original](../../../paper/every-ranking/matching.pdf) | [4](../../v4/matching/codex-initial.md) | [3.5](../../v4/matching/claude-initial.md) | 3 | 3 | All 13! orders via score-aware rematching. A random overtake is extremely rare on GPQA. |
| [B · Same Expected Scores](../../../paper/matching/matching.pdf) | [4](../../v4/matching/codex-revision.md) | [3](../../v4/matching/claude-revision.md) | 3.5 | 3 | Coordinated draws preserve row marginals while changing winners. |
| [X · Uniform Shuffles, separate branch](../../../paper/shuffle/shuffle.pdf) | [4](../../v4/shuffle/codex-initial.md) | [3](../../v4/shuffle/claude-initial.md) | 4 | 3 | An option-order experiment and an exact test using two fresh shuffles. |
| [C · Every Ranking, expanded](../../v4/extensions/ranking/anonymous.pdf) | [4](../../v4/extensions/ranking/codex-initial.md) | [3.5](../../v4/extensions/ranking/claude-initial.md) | 3.5 | 3 | Measured downstream consequences on held-out prompts. |
| [D · v1 · What Every Pairwise Leaderboard Leaves Out](../../../paper/ranking-decision/paper.pdf) | [4](../draft-v1/codex.md) | [3](../draft-v1/claude.md) | 3.5 | 3.5 | An exact characterization of what exhaustive balanced pair totals identify. |
| [E · v2 · What Can a Reward Model Leaderboard Certify About Best-of-K?](../../../paper/ranking-reports/paper.pdf) | [4](../draft-v2/codex.md) | [3.5](../draft-v2/claude.md) | 4 | 3.5 | Bounds for missing columns, optimal designs and published-table audits. |
| [F · v3 · Should a Judge See More Answers?](../../../paper/ranking-systems/paper.pdf) | [4](../draft-v3/codex.md) | [3](../draft-v3/claude.md) | 4 | 2.5 | A change in the initial roster reverses the effect of adding candidates. |
| [G · v4 · Every Reward Model Ranking, Twice](../../../paper/ranking-certification/paper.pdf) | [4](../draft-v4/codex.md) | [3.5](../draft-v4/claude.md) | 3.5 | 3.5 | Two distinct rankings on one archive, then the sixteen-column ambiguity. |
| [H · v5 · Which Reward Model Wins at 32?](../../../paper/ranking-certification-final/paper.pdf) | [4](../draft-v5/codex.md) | [3](../draft-v5/claude.md) | 4 | 3.5 | Three late columns settle the same GPQA decision. |
| [I · v6 · Which Reward Model Wins at 32?](../../../paper/ranking-submission/paper.pdf) | [4](../draft-v6/codex.md) | [3.5](../draft-v6/claude.md) | **4** | **4** | Two columns suffice. Compares designs at common omitted sizes and tightens scope. |

**Did it improve?** On first reads A, C, E, G and I tie. In a direct comparison both readers move from 3 on A to 4 on I. Codex orders its top group I, X, H, E, F. Claude prefers I, then H, followed by E and G. Claude explicitly distinguishes a 4 in comparison from a 3.5 standalone recommendation for I. These are single judgments with different context and sometimes different supplemental material. Half-point differences cannot establish a trend by themselves.

## What changed the scientific case

1. **A through C exposed the difference between what is possible and what happens often.** With access to the scores one can construct a common GPQA test for any ranking. With independent uniform legal assignments the released runner-up strictly overtakes the leader roughly 1.4 times per million. On IFEval, 25.59% disagreement in selected models across two random tests translated to 6.91% disagreement in correctness on held-out rows. Averaging over opponents gained just 0.32 percentage points on those folds. That evidence makes a broad claim of routine instability difficult to defend.
2. **D and E made the paper stronger.** Under strict scores, common nontrivial grade counts and at least two rows, all pooled balanced matching totals identify the circular grade order of each row and the aggregate complete-pair win count. Among best-of-K accuracies, only the first two are universally determined. This is the result both readers would build around. E gave a constructive answer for readers with a short table. In one published comparison, specified tolerances and a tie statistic certify 246 of 247 missing winners by expected rubric quality. A second table yields only 22 of 900 missing signs. The two applications show when to abstain.
3. **F split the readers most.** Adding candidates gained 6.37 points starting from a random four and lost 8.98 starting from four historical leaders. Codex valued the practical surprise. Claude penalized a failed primary prediction and the difference between roster expansion and the theorem's fixed exposure. The effect answers a different question. Both would keep F separate, along with B and X.
4. **G, H and I supply the strongest explanation.** With the GPQA questions, grades and tested scores fixed, two hypothetical score completions match all 208 rounded entries through 16. Each gives a different winner at 32 by 2.246 points. With the actual report at 30 and 31 alone, Athene's guaranteed lead at 32 is at least 0.256 points. Adding 29 raises it to 0.579. The two results concern different disclosures on the same archive. On all five released PPE panels, the pair leader actually wins at 32.
5. **The experiments narrowed what we can promise.** Among 22 sizes absent from both five-column reports, certified near-optimal choices increased from 12 to 20 and from 12 to 21 on the two MATH panels. Interpolation was already correct throughout the masked grid tests. The translation replication certified zero omitted choices within 0.1 points. No reversal in the 16-panel census cleared its simultaneous prompt band. The experiments support auditing what a report guarantees. They leave improvement in held-out decisions unproved.

## Which version to submit

**At the time of the comparison I recommended the [edited manuscript](../../../paper/ranking-edited/paper.pdf).** The project has since returned to the scored V6 as its baseline. This comparison ended with I. The subsequent focused revision received [separate blind reviews](../draft-v7/README.md), scoring 4 from Codex and 3 from Claude. The scientific claim is that a reader can sometimes certify a missing winner on fixed answers from two carefully placed measurements, even where many earlier measurements leave both outcomes possible.

- **Codex** favors the concrete 32-answer question, a brief statement of the two arbitrary orders and a primary application to auditing tables already published. It sees a credible oral presentation built around the two-column calculation. [Title, abstract and page plan](codex.md#5-the-eight-page-paper-i-would-submit)
- **Claude** favors E's general title and focus. It would move the rematching construction to the appendix, explain the strict-score assumptions early, and foreground the absence of a demonstrated gain over interpolation. It remains skeptical of oral prospects. [Title, abstract and page plan](claude.md#4-proposed-eight-page-paper)
- **Editorial decision.** Keep the concrete question and the short proof, put the theorem's assumptions in the abstract, and move the detailed all-orders construction and held-out rematching analysis to the appendix. Lead with the real five-panel agreement. Use the published-table audit and its unresolved case to show why a reader might care. Recommend publishing the full curve or rank means when available. The paper should earn its significance through what it proves and lets a reader verify.

### Corrections and evidence checks

- Codex caught conflicting descriptions of top ties. [The implementation](../../../paper/extensions/crossfit.py#L31-L53) integrates one shared random priority order for the two judges on each held-out row. Appendix D in I incorrectly describes independent choices. The edit corrects the protocol. The [saved 6.91%](../../../paper/extensions/crossfit.json) is unchanged.
- Claude requested a comparison of uncertainty in a pairwise gap. The edit removes the individual-profile comparison from the abstract and gives one retrospective example using the saved [bounds](../../../rank2/evidence/shape/ppe_ifeval_shape.json) and [paired band](../../../rank2/evidence/census/ppe_ifeval_census.json). On 510 complete IFEval rows, separate reporting bounds put Skywork's lead over Nemotron at three in [−1.305, 1.482] points. The full curve gives +0.099. The simultaneous 95% paired prompt band has half-width 7.96. This illustrates one close call. Intervals spanning zero alone cannot establish that both orders are possible.
- The edit gives the four denominators behind 29 of 33, clarifies the worst-over-budgets AUC entry and distinguishes published expectations from sampled replays. The [paper audit](../../../paper/ranking-edited/audit.py) checks the IFEval example and the earlier headline arithmetic. No new experiments were run.

## How to audit the reviews

The [blind version record](../draft-v6/VERSION.md) pins I at commit `4b878c86`. Codex (GPT-6.3 Astra High) and Claude Opus 5.5 High each received one standalone review request with the same role, complete manuscript text, eight rendered pages and selected supporting material. Two separate sessions then compared the nine main papers and the option-shuffle alternative. Each received all 217 pages as extracted text including appendices, plus the ten rendered first pages. Codex read forward and Claude read backward. Both knew chronology, neither received earlier reviews, and both confirmed complete text. They could inspect arithmetic but could not execute the supplements. See the [role](ROLE.md), [questions](QUESTION.md), [input hashes](inputs.json), [earlier review record](../../v4/VERSIONS.md) and [packet builder](packet.py). Early first-read reviews used anonymized review copies. The history packets use the linked archive PDFs.

Run `python3 -B reviews/rank2/history/check.py` from the repository root to check the source hashes, blind results, attribution and chronology. The original reviews remain unchanged.
