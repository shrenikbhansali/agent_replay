# What the first reads establish and what the saved runs can answer

[Exact submission](https://github.com/shrenikbhansali/agent_replay/blob/7146129ffc3d250873ba6b95a15742eb6466d378/paper/relay/anonymous.pdf) · [Manifest](manifest.json) · [Claude](claude-initial.md) · [Codex](codex-initial.md) · [Score history](../VERSIONS.md)

Both assessments are first reads of the same anonymous 19-page draft. Codex GPT-6.3 Astra xhigh gives 4 soundness, 4 excitement, 4 overall and high oral potential. Claude Opus 5.5 High gives 3.5 soundness, 3 excitement, 3 overall and limited oral potential. Both give confidence 4 and reproducibility 3. The 4/4 target remains unmet. The previous 56-page draft also received 4 and 3 overall. Codex's excitement decreased from 4.5 to 4 in these two independent sessions.

The readers agree on what to trust. Reassigning the learner's display has a large effect with this judge and training protocol. Single successes can carry position information even when a verifier leaves only one possible demonstration. Both reviewers emphasize that the three seeds recur across tests. Codex sees an actionable mechanism. Claude questions the reach of an experiment with a selected judge and students near chance on disagreements. Both want more access to the upstream measurement.

## Descriptive checks after both scores

Run `OPENBLAS_NUM_THREADS=1 python3 paper/relay/residuals.py` from the repository root. These are new calculations from the submitted [arrays](../../../paper/calculation/channels.zip). Neither reviewer saw them. They describe fixed fitted models on reused questions. There was no new training, follow-up scoring or test reserve.

### What happens to the same question?

These are distributions over conflict problems, averaging equally across letterings, fitted seeds, teaching directions and tasks. A miss includes a malformed reply. The last column is the magnitude of the accuracy difference across placements for one trained student, taken before averaging.

| Redraw on | Correct both orders | Correct one order | Miss both orders | Average accuracy | Mean absolute placement gap, pp |
|---|---:|---:|---:|---:|---:|
| Neither | 27.68% | 37.00% | 35.32% | 46.18% | 28.47 |
| Ties | 34.41% | 23.69% | 41.90% | 46.25% | 6.95 |
| Singles | 31.69% | 31.67% | 36.65% | 47.52% | 20.53 |
| Both | 34.68% | 22.20% | 43.13% | 45.77% | 5.80 |

Across all six direction and task averages and 31 of 36 comparisons by fit and lettering, the fraction correct both ways rises under independent placement. The fraction missing both ways rises in 33 of 36 comparisons. Average accuracy equals the fraction correct twice plus half the fraction correct once. Redrawing makes correctness less dependent on order. It does not make the model uniformly more capable. An individual student's average absolute gap of 5.80 pp is distinct from the 4.37 pp average magnitude of the interaction across histories. Both can miss question-level switches.

The students match neither final value with a well-formed answer in 31.80% of Linked and 35.42% of Independent replies. Malformed replies comprise 0.83% and 0.76%. Exactly matching the entire trace of either proposal occurs in 56.62% and 50.36%. This rules out an explanation in which every response is the exact execution of one proposal. Selecting by position and imperfectly executing remains plausible. No unaided capability claim follows.

### Which acceptance decisions actually changed?

The item order and both display coins match across histories in the released records. Count attempts on single successes, pooling both teacher families and their three seeds. These are repeated attempts on 768 questions.

| Stage | Correct placement for teacher | Both histories | AB only | BA only | Neither |
|---|---|---:|---:|---:|---:|
| Verification | First | 1,082 | 585 | 72 | 535 |
| Verification | Second | 879 | 50 | 663 | 742 |
| After batch trim | First | 1,070 | 581 | 75 | 548 |
| After batch trim | Second | 876 | 50 | 662 | 746 |

Before trimming, 1,370 of 4,608 paired attempts (29.7%) change acceptance, exceeding the 1,126 lower bound Codex derived from marginal counts. After trimming, 1,946 are common to both, 631 appear only in AB, and 737 only in BA. The 7.4 pp allocation from redrawing singles includes common rows, which could change how the model uses other examples. Quantifying that distinction calls for a separate intervention.

### How large is the residual relative to measurement noise?

We draw 10,000 question samples within each task and direction, preserving every treatment and the three fitted pairs for a question. Center each resampled interaction around its own observed signed effect before taking its magnitude. This gives a **question-sampling reference conditional on the observed fits**. Its mean for Independent is 1.31 pp on accuracy and 1.03 pp on the specified mistake, compared with observed magnitudes of 4.37 and 3.11. This comparison cannot attribute the excess to the original lettering. It omits training noise and the choice of examples. In particular the Qwen student's signed residuals averaged over tasks are +4.85, −9.26 and −0.75 pp across the three seeds.

Swapping AB and BA inside an entire fitted pair multiplies the signed interaction by −1. It leaves the absolute measure exactly unchanged. A useful full null needs independent retrainings with the same collection policy. A question-level label permutation would ignore the dependence induced by each trained model.

### Does changing the instruction remove the effect?

On the primary conflicts, requesting only the final answer gives mean signed interactions of 6.87 pp with Linked and −0.45 pp with Independent. Only 53.14% and 53.97% comply with the one-number requirement, so this test confounds instruction and format compliance. On the separate constructed ASDiv, SingleOp and SVAMP one-operation conflicts, both instructions require one number. With work requested, mean accuracy is 84.10% and 85.61%, and the signed effects are 17.90 and −0.61 pp. With the direct instruction, accuracy is 95.95% and 97.77%, with effects of 5.40 and +0.15 pp. The operations and distractors are selected using the answer key, and SVAMP overlaps the primary task. These checks motivate testing strong learners under a more natural format. They cannot establish prevalence.

## What could change the assessment?

1. Fix the small but consequential wording issues first. Restrict the three-bit statement to **uniform** pairwise distributions. Name the smallest **signed** forecast and separately score the smallest magnitude before recommending any judge. Identify Mistral explicitly beside its 5.2–15.6 range. Distinguish a placement gap, a contrast between two histories and correctness in both orders.
2. Use a moderately sensitive judge selected by a rule fixed without student outcomes and a learner shown on held-out development problems to discriminate above chance. Include a weak judge as a negative control. Reserve unused public problems, separate fitted seeds from question samples and fix one primary decision before collection. Keep the original benchmarks visible as discovery evidence.
3. Test redrawing only the single successes retained under exactly one history versus only those shared by both. Evaluate symmetric acceptance with a matched example count, equal teacher-call cost and average accuracy reported alongside both-order success. Include independent draws under identical lettering to estimate the training variance of the absolute effect.
4. Release the expression prompt, grammar, pair sampling, permissible proposal and generation records, and an independent program checking execution against keys. The submitted driver begins after proposal verification.
5. Revisit a new first read after a substantive change to the evidence. Keep all valid reviews. A higher hypothetical score after revisions does not count.
