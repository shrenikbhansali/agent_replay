# V10 · When Does a Best-of-K Leaderboard Determine the Winner?

[Scored manuscript](../../../paper/ranking-disclosure/paper.pdf) · [Archive](../artifacts/draft-v10.zip) · [Writing consultations](../writing-v10/README.md)

**The overall scores stayed the same.** Claude again rated the submitted draft 3.5 for a borderline conference recommendation. Its 4 is conditional on revision. Codex recommended conference acceptance. Both checked the theorem and the hand calculations. Neither reader recommended an award. Claude favored a poster in the current form. Codex saw good oral potential.

| Reviewer | Overall V9 → V10 | Soundness | Excitement | Confidence | Reproducibility |
|---|---|---|---|---|---|
| [Claude V9](../draft-v9/claude.md) → [V10](claude.md) | 3.5 → 3.5 | 4 → 4 | 3 → 3 | 4 → 4 | 4 → 4 |
| [Codex V9](../draft-v9/codex.md) → [V10](codex.md) | 4 → 4 | 4.5 → 4.5 | 4.5 → 4 | 4 → 4 | 4 → 4 |

## Why the score did not increase

Claude welcomed the separation of prediction, identification and sampling, the coverage result, the explicit negative findings and the verification code. It still considered the paper too dense. Both readers questioned how many ambiguous cases would survive the original row counts and how much depended on the uncertainty threshold. Claude requested individual comparisons and a stronger link to partial identification. Codex identified the boundary case where literal rounding can exclude a tie even though closed intervals touch. No archived decision lies on that boundary.

One question requires care. With the archived grades held fixed, coverage is fixed too. For the 20 above-band signs that coverage settles, the number of possible fixed-grade reversals is therefore exactly zero. A fixed-grade counterexample must instead come from one of the remaining 138 cases. The separate [IFEval construction](fixed.py) answers this concern for eight of those cases on the same rows, including all 65 printed cells and all tested scores. It was derived after the reviews and received no credit in the scores above.

## What the new evidence establishes

Across the 515 sizes omitted by the short reports, linear interpolation in size or log size chose the actual winner every time. The scientific question is when a reader can establish that conclusion from a report. Each disclosure below includes the exact slot pass rate and percentages at powers of two rounded to two decimals. The same rows and answers underlie all judges in a panel.

| What the reader sees | Strict winners proved | Winners open to reversal | Every fixed choice can lose over 1 pp | Signs proved among 58 observed leads above the band | Guaranteed leads above the band |
|---|---:|---:|---:|---:|---:|
| Short table | 251 | 264 | 183 | 38 | 2 |
| Also the fraction of rows with a passing answer | 316 | 199 | 109 | 58 | 8 |
| Also the complete pass-count histogram | 377 | 138 | 80 | 58 | 15 |

These are sharp classifications under the paper's assumptions, which allow replicating rows. The positive certificates also hold at the original sample size. The reversal witnesses need not fit that size. Each band is an estimated 95% simultaneous half-width for paired prompt resampling within one panel. It requires data beyond the report.

The one-number disclosure certifies 65 more winners across nine panels. It settles all 20 previously unresolved signs among the 58 above-band cases. Those 20 are sizes 20–29 on each of two related MATH panels. None of their new guaranteed leads clears the band. Even the full histogram puts only two of those guarantees above the band. All 61 further signs resolved by the full histogram concern measured leads inside the band.

**A concrete use.** On M7 at 28, the report is compatible with Skywork beating PRM by over 1.22 points. If the reader also knows that 123 of 733 questions have no passing answer, three printed values prove a PRM lead of at least 1.324 points. All columns give 1.659 points rounded down. The full data give 3.453 points against a 2.046-point band. This example appears on page 4 and is reproducible with the [reader](../../../paper/ranking-disclosure/joint_audit.py) and [example input](../../../paper/ranking-disclosure/example.json).

## How to check the record

The [writing consultations](../writing-v10/README.md) happened before the new coverage calculation. For scoring, both models used fresh sessions with the [same role as V9](ROLE.md), [identical text and supplementary excerpts](REQUEST.md), and all eight main pages as images. The [manifest](VERSION.md) records the frozen PDF and exact inputs. They could inspect selected code as text. They could not execute it or open the full supplement. A score is one simulated reader's assessment of this particular manuscript.

The [verification receipt](replay.txt) is from a clean extraction. All 30 unit tests, the rational checks and four independent GPQA checks on the pinned files passed. The separate PDF audit checked 47 table rows. The checks use archived measurements and bootstrap widths. They do not rerun inference or resampling.

From the repository root, the following commands check the review records, unpack the supplement and repeat the offline verification. Pass the absolute path of the pinned PPE folder to the verification script to add the four source checks.

~~~bash
python3 -B reviews/rank2/draft-v10/verify.py
work=$(mktemp -d)
unzip -q reviews/rank2/artifacts/draft-v10.zip -d "$work"
(cd "$work" && bash rank2/verify_disclosure.sh)
(cd "$work"/paper/ranking-disclosure && python3 -B joint_audit.py example.json)
~~~

The [source](../../../paper/ranking-disclosure) builds with `bash paper/ranking-disclosure/make.sh` in the original TeX environment. Preserve the frozen copy for any future comparison.
