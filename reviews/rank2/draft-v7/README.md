# Focused revision of Paper 2 · V7

[Reviewed PDF](../../../paper/ranking-edited/paper.pdf) · [Codex review](codex.md) · [Claude review](claude.md) · [Version and hashes](VERSION.md) · [Earlier papers](../../../PAPER_2_DRAFT_COMPARISON.md)

**Codex recommended the main conference. Claude recommended Findings.** The target of two blind overall scores of at least 4/5 remains unmet. Each score below comes from a fresh standalone review. The earlier historical comparison ended with V6.

| Reader | Overall | Soundness | Excitement | Confidence | Reproducibility | Oral potential |
|---|---:|---:|---:|---:|---:|---|
| [Codex V6](../draft-v6/codex.md) | 4 | 4.5 | 4.5 | 4 | 4 | High |
| [Codex V7](codex.md) | 4 | 4 | 4.5 | 4 | 4 | High |
| [Claude V6](../draft-v6/claude.md) | 3.5 | 4 | 3 | 4 | 4 | Modest |
| [Claude V7](claude.md) | 3 | 4 | 2.5 | 4 | 4 | Limited |

All numeric scores are out of five. Claude's 3.5 for a possible future revision is separate from its 3 for this PDF. Both reviewers gave soundness 4 and checked the central proof steps and late-column arithmetic. A single read per model does not establish that an editorial change caused a half-point move.

## What the split means

Codex sees value in being able to prove which choice follows from an incomplete report. Its chief reservation concerns computational certificates it could not run from the review excerpts. It also wants a demonstration of what happens where the leader changes and a clearer account of reporting precision.

Claude asks what that proof buys someone selecting a model for new prompts. The IFEval illustration puts a 0.099-point archived lead next to a 7.96-point simultaneous paired bootstrap half-width. That makes the transfer limitation concrete. Claude sees the identification theorem as the strongest contribution, considers the late-column arithmetic intuitive and finds the later empirical sections too dense.

**Editorial judgment.** Keep V7's corrected methods and use Theorem 1 to explain the scientific advance. Show the sixteen-column construction as a worst-case example under two-decimal reporting. Use the two-column proof to teach the result. Readers with scores should publish mean grade by rank and prompt-level uncertainty. Readers with only a table can bound loss on those answers. The evidence leaves open whether doing so improves model choices on new prompts.

## What the existing evidence answers

**How often would a reader have to abstain?** I counted entries in the [saved reporting results](../../../rank2/evidence/generators/) using the four panels and splits of Table 2. For each panel I restricted the comparison to the same 22 budgets absent from both five-column reports. An entry counts as unresolved if its certified loss bound exceeds 0.1 percentage points. The counts describe a reader who insists on the stated guarantee. They are not observed user behavior.

| Panel | Powers of two, unresolved | Designed table, unresolved |
|---|---:|---:|
| M1 | 10/22 | 2/22 |
| M7 | 10/22 | 1/22 |
| L-G | 0/22 | 0/22 |
| L-M | 8/22 | 1/22 |
| **Total** | **28/88** | **4/88** |

Across each grid's own 104 omitted entries the corresponding counts are 30 and 6. The common set makes the comparison fairer. The recommended choices and both interpolation baselines had zero realized loss on these four panels. On translation all 30 omitted choices remained uncertified at the same tolerance. The useful result is a reduction in unresolved cases on the math and reasoning panels. It does not establish an advantage over interpolation in accuracy. This is a retrospective summary of saved results, outside the scored PDF.

**Did the GPQA score exchanges stay within generators?** [Figure 1's verifier](../../../rank2/verify_sixteen.py#L32-L54) enforces the pass count and grade constraints and allows exchanges across generators. The separate 1.79-point same-generator guarantee concerns arbitrary orders before the sixteen-column constraint. It supplies no bound for the stronger case.

## What was checked

The [frozen version record](VERSION.md) identifies the exact PDF and inputs. I compared the review request with [v6](../draft-v6/VERSION.md). Replacing just the manuscript text reproduces the new text request byte for byte. Both reviewers saw the complete 22-page text, the eight main pages rendered as images, the same anonymous [review instructions](ROLE.md), and [selected supplementary files](REQUEST.md). Each had one fresh session with no access to prior reviews, target scores, replies or the other reader. Scores in the [historical comparison](../history/README.md) belong to the earlier manuscripts.

The reviewers could inspect the included material. They could not execute the checkers. I verified the following separately using the [v7 archive](../artifacts/edited.zip) and existing data. These checks did not change the scored manuscript.

| Question | Verification | Result |
|---|---|---|
| Does the package contain the reviewed PDF? | File comparison and SHA-256 manifest | Identical PDF, all file hashes passed |
| Are both GPQA completions valid on the source archive? | [Reconstruction](../../../rank2/verify_sixteen.py) with pinned PPE inputs | All 208 rounded entries agree per completion. Opposite leads of 11.5/512 |
| Do the late columns settle that choice? | [Public inputs](../../../rank2/verify_three.py) and [paper audit](../../../paper/ranking-edited/audit.py) | Athene's guaranteed lead is at least 0.256 points using two columns and 0.579 using three |
| Can the design and publication checks run offline? | `python3 -B -m rank2.release_check` from the extracted package | Five grid certificates, 94 rounded table audits and both published comparisons passed under the stated assumptions |
| Where are the two synthetic panels at three checked? | `python3 -B rank2/rubric3.py` and `python3 -B rank2/rubric5.py` | At three, Moderate is 28.57794 and Strict is 28.52526 or 28.59156. The five-level constraint also certifies Strict at five |
| What else ran? | Four unit test modules, translation check, paper audit, rematching and joint verifiers | 27 tests, 15 translation reports, 47 table rows, both ranking constructions and the retrospective IFEval arithmetic passed |

These checks verify the supplied arithmetic, saved evidence and selected source-level reconstructions. They do not validate every source label, regenerate bootstrap samples, or measure generalization to new prompts.

## A precision caveat worth keeping

Codex raised a point about the two-decimal GPQA example. I checked the [unrounded differences](../../../rank2/evidence/verified_sixteen.json). At three candidates the Athene–Nemotron leads are 1.701227 and 1.703964 percentage points in the two completions. Their difference exceeds 0.002 points. If each judge's accuracy rounded to the same three-decimal percentage in both tables, the two leads could differ by at most 0.002 points. These particular completions are therefore distinguishable at three decimals. This leaves open whether different completions could agree at that precision. The identification theorem about pooled pair totals does not depend on rounding.
