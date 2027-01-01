# When Does a Short Leaderboard Determine the Best-of-\(K\) Winner?

**Make this a paper about what published evidence establishes, not how to select better reward models.** The strongest contribution is a sharp, independently verifiable account of what a reader can infer about an unreported comparison. The histogram result gives that theory a surprisingly practical consequence. The perfect interpolation result makes the distinction scientifically interesting rather than embarrassing.

## First paragraph

> Sixteen columns can be too few. Two can be enough. On GPQA, Athene beats Nemotron by 0.684 percentage points when each selects one answer from 32 candidates. Could a reader establish that victory without seeing the result at 32? Even given the answers, their grades, every score used in the pairwise evaluation and all 13 judges’ rounded accuracies at every size from one through sixteen, the answer is no. Yet the rounded accuracies at 30 and 31 alone establish that Athene beats every rival.

Keep the preview's juxtaposition. It is considerably stronger than opening with the exhaustive-pairing theorem.

## Abstract

> Can a leaderboard establish which reward model best selects an answer from \(K\) candidates when it does not report that size? Across 16 evaluation panels, interpolation recovered every winner at 515 omitted sizes. Yet only 251 winners followed from the rounded tables, pool widths and pass rates alone, allowing arbitrarily many questions. We characterize which accuracy curves multiple judges can realize on common binary answers and give independently checkable certificates. Reporting the distribution of passing answers per question, once for all judges, establishes 126 additional winners. The resulting 377 certificates include all 58 comparisons whose measured leads exceed a paired prompt bootstrap band, although only 15 guaranteed leads exceed that band. Even on fixed GPQA answers, sixteen early columns leave the winner at 32 undetermined while two later columns settle it. Our results distinguish predicting a winner from establishing one.

## Organize the proofs around one insight

**The answers constrain all judges through a shared supply of passing slots.**

Start with the standard rank-weight formula, crediting prior work. The original contribution is what comes next: independently optimizing judges is legitimate only if their proposed rank profiles can coexist on the same answers.

Explain the capacity argument before naming majorization. A question with three passing answers can contribute at most three passes to any five ranks, however cleverly a judge orders them. Consequently,

\[
\sum_{i=1}^{s}x_i^\downarrow\leq \mathbb E[\min(M,s)].
\]

The remarkable fact is sufficiency, with equality at \(T\) and replication allowed. Give the integral-flow proof in the body. Explain why concentrating unknown pass counts on adjacent integers simultaneously maximizes every capacity. This unifies the basic table, partial histogram and full histogram in one theorem.

Then show how to **check** a certificate: combine printed columns, charge their rounding errors, and place each row's passes on the largest remaining coefficients. The GPQA extrapolation is the accessible first example of this reasoning. Retain the rational witnesses for possible losses and the literal-rounding qualification.

## Make the reporting result more memorable

Restore the missing intermediate disclosures. They are arguably the best practical finding in the supplied material.

| Additional information shared across judges | Strict certificates | Among 58 measured leads above band |
|---|---:|---:|
| None | 251 | 38 |
| Fraction with no passing answer | ≥297 | 53 |
| Fractions with 0–3 passes | ≥324 | 58 |
| Full histogram | 377 | 58 |

The first addition is simply the complement of full-pool pass@\(T\). A familiar generator statistic can strengthen a comparison between reward models without collecting another judge score. Explain that partial-summary counts are exhibited certificates, not optimized totals; disclose the retrospective search and show the complete sequence in the appendix.

Restore the consequential ambiguity statistic too: cases where **every fixed choice can lose over one point** fall from 183 to 80.

## Keep three questions visibly separate

- **Selection:** Both interpolators got 515/515. Nearest-column selection missed only three. Requesting 264 missing columns changed no interpolated choices.
- **Identification:** A strict winner requires a positive worst-compatible lead against every rival. Positive certificates survive fixing the original row count; the 138 remaining ambiguities may require replication. Alternatives are budget-specific.
- **Prompt uncertainty:** The band comes separately from the archive, not the table. All 58 above-band measured leads occur on three panels. The 20 newly certified cases are adjacent sizes on two MATH panels; only two of their guaranteed leads clear the band.

Do not combine the 512-row GPQA construction with the 508-row census estimate. Preserve the extreme exchanges, third-decimal sensitivity and actual PPE winners. Explicitly distinguish fixed scalar scores, uniform subsets without replacement and uniform top ties from pair scoring, sampled replays and fresh generations.

## Demonstrate a real use

Give Abdaljalil et al.'s Table 8 a substantial worked subsection. A reader considering six candidates can cite Strict's lower bound of 29.8149 against Moderate's upper bound of 29.7977. At five, published tie information settles the comparison; at three, two compatible panels genuinely reverse it. Explain why the **Predicted**, not Observed, columns are appropriate. This demonstrates certification, useful additional disclosure and justified abstention in one published comparison. The margins are small; claim no deployment benefit.

## Spend the eight pages deliberately

1. GPQA puzzle and two-column certificate.
2. Selection versus identification; evaluation model and related work.
3–4. Joint feasibility, sharp bounds and verification.
5. Archived census and histogram disclosures.
6. Prompt uncertainty, sensitivity and negative evidence.
7. Published-table application.
8. Reporting recommendations, scope and conclusion.

**Move both the circular-order theorem and minimax design proofs to appendices.** The former is elegant but answers a different observation problem. Give minimax design one paragraph: on 80 shared omissions, even spacing beats minimax placement 34 to 15 on guaranteed leads exceeding the band. Preserve the failed WMT replication. Cut rematching permutations, call-cap policies and auxiliary prediction exercises from the narrative.

The enduring skeptical objection is practical necessity: why audit a sparse report when authors could release the curve? Concede it. Recommend publishing the target column or full rank profile whenever feasible. The contribution is a way to establish exactly what existing evidence supports when that better disclosure is unavailable—not evidence that sparse reporting or worst-case selection is preferable.
