# How much of the histogram does a reader need?

This retrospective calculation uses the same 16 panels as V9 and the two-page note. No new model evaluations were performed. We inspected several summaries after seeing the archive, including the fractions at both endpoints and bounds from a single truncated pass-count moment. Here we show the entire sequence of the first zero through four bins. These numbers count certificates we can exhibit. They do not establish the smallest disclosure or the greatest possible number of certificates for any partial summary.

Every report includes the width, exact pass rate over slots and percentages at powers of two rounded to two decimals. Let M be the number of passing answers on a row. A bin gives the exact fraction of rows with a specific value of M. It is common to all judges. The first bin is the fraction with no passing answer. Its complement is the fraction with at least one passing answer in the entire pool.

| Added exact proportions | Strict certificates found / 515 | Among the 58 measured leads above the band | Certified lead itself above the band |
|---|---:|---:|---:|
| None | 251 | 38 | 2 |
| Zero passes | 297 | 53 | 7 |
| Zero and one | 310 | 55 | 8 |
| Zero through two | 316 | 57 | 8 |
| Zero through three | 324 | 58 | 8 |
| Full distribution | 377 | 58 | 15 |

The four proportions yield **at least 324** certificates. In particular they establish the winner on the archived answers in **all 58** cases with a measured gap above the paired prompt band. This last count is exact by exhaustion. All 58 come from three panels. All 20 additional above-band cases come from two of them, M1 and M7, at ten adjacent sizes each. The first three bins already cover 57. The remaining case for this procedure is M1 at 24. We do not claim four bins are necessary. Even the full histogram gives only 15 minimum leads larger than the separately estimated bands under the replication model. The 126 additional strict certificates from the full histogram occur on 12 panels.

## Why the same proof works

Suppose the report gives the first r bins and the exact mean of M. The remaining tail has known mass and mean. For any integer s, the sum of the s largest coordinates of a mean grade-by-rank profile is bounded by the average of min(M,s). On the unknown tail, min(M,s) is concave in M and linear between neighboring integers. Replacing the tail by the two adjacent integers bracketing its conditional mean maximizes the bound for **every** s at once. For an empty tail there is nothing to replace. The resulting histogram is itself compatible with the reported summaries. This includes r = 0, where the constraints reduce to each coordinate lying in [0,1] with the specified sum.

Intersect the resulting prefix inequalities with the reported column constraints for each judge. The common-answer flow construction in the note realizes all rational feasible profiles jointly under arbitrary replication, so the characterization of the feasible set is sharp. Any positive certificate also applies at the original row counts. For the numerical lower bounds above we reuse existing coefficients from the unrestricted and full-histogram proofs, taking the tighter valid bound in each direction. We do not optimize over coefficients for partial histograms. Full-data information was used to find the proofs. Checking a supplied proof needs only the stated disclosures and coefficients, with the separate band for uncertainty comparisons.

## Panel breakdown

Columns for zero and zero through three count exhibited certificates. The panel names h6, h7 and llama_gsm correspond to M7, M1 and L-G. The last column compares the minimum lead to the archived band with the full distribution known.

| Panel | Omitted | Measured > band | Table | + zero | + zero to three | + full | Full guarantee > band |
|---|---:|---:|---:|---:|---:|---:|---:|
| college_math | 57 | 0 | 5 | 11 | 12 | 34 | 0 |
| gaokao2023en | 57 | 0 | 14 | 17 | 26 | 34 | 0 |
| gsm | 26 | 0 | 19 | 23 | 26 | 26 | 0 |
| h6 | 26 | 21 | 15 | 25 | 26 | 26 | 9 |
| h7 | 26 | 18 | 15 | 20 | 25 | 26 | 4 |
| llama_gsm | 26 | 19 | 26 | 26 | 26 | 26 | 2 |
| llama_math | 26 | 0 | 17 | 21 | 23 | 26 | 0 |
| math_extra | 26 | 0 | 3 | 8 | 10 | 16 | 0 |
| minerva_math | 57 | 0 | 32 | 40 | 43 | 48 | 0 |
| olympiadbench | 57 | 0 | 29 | 30 | 31 | 33 | 0 |
| ppe_gpqa | 26 | 0 | 9 | 9 | 9 | 9 | 0 |
| ppe_ifeval | 26 | 0 | 0 | 0 | 0 | 1 | 0 |
| ppe_math | 26 | 0 | 17 | 17 | 17 | 19 | 0 |
| ppe_mbpp_plus | 26 | 0 | 26 | 26 | 26 | 26 | 0 |
| ppe_mmlu_pro | 26 | 0 | 23 | 23 | 23 | 26 | 0 |
| rb | 1 | 0 | 1 | 1 | 1 | 1 | 0 |
| Total | 515 | 58 | 251 | 297 | 324 | 377 | 15 |
