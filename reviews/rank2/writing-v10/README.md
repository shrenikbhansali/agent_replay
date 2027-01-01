# Writing V10 from V9

The [request](QUESTION.md) asked two independent advisers to stress-test the same preview against [the scored predecessor](../../../paper/ranking-proof/paper.pdf), the histogram proof and the first partial-information bounds. [Claude](claude.md) and [Codex](codex.md) both recommended building the paper around what an independent reader can prove from an incomplete report. These were writing consultations. The [blind reviews](../draft-v10/README.md) used new sessions.

## How the advice changed the paper

* **Opening.** The abstract leads with Claude's central puzzle. Interpolation picked all 515 winners while the short table and exact pass rate proved 251. The introduction follows Codex's GPQA opening, where sixteen early columns leave the winner open and two late columns prove it. Page 1 separates prediction, identification and prompt sampling. Page 2 gives the arithmetic immediately.
* **Theory.** Pages 3–4 credit the Gale–Ryser criterion and show why the endpoints for independent judges can be realized on the very same passing slots. The proof handles the pass rate, the fraction of rows with a pass, a subset of pass counts and a complete histogram. The result allows replication. A separate construction on the actual 512 GPQA rows proves ambiguity at the original size for that report. The pairing theorem and optimal grid calculations moved to the appendix.
* **Application.** On page 4 a reader can establish the winner at 28 using three printed values and one shared statistic. On pages 6–7 the graded rubric audit resolves 246 of 247 omitted comparisons under an explicit tolerance. The latter uses rank intervals and tie information. It makes no binary sharpness claim.
* **Scope.** The measured lead exceeds the paired band in only 58 cases, all on three panels. The 20 such signs newly proved by coverage occur at ten adjacent sizes on two related panels. Certification changes zero interpolation choices. The negative translation result remains in the main text.

## A result that changed after the consultations

The advisers had sufficient proofs for 297 decisions using coverage, including 53 of 58 above-band signs. They had sufficient proofs for all 58 using the first four pass-count fractions. The missing five had no counterexample. Reoptimizing with the single upper bound on every rank mean gives 316 strict signs and all 58. The additional four-bin information still certifies at least 324 signs. The paper distinguishes the sufficient counts from the sharp ones and keeps the search history in Appendix A.

The [proof checks](../../../paper/ranking-disclosure/census.py) use rational arithmetic on archived reports, saved profiles, proof coefficients and earlier band estimates. There were no new scoring runs on the datasets. This result is retrospective. A new benchmark need not show the same pattern.
