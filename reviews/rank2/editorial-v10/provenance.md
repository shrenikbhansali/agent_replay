# What the readers saw

These are editorial consultations. No new blind scores were requested or awarded. The last scored paper is the unchanged V9. The consultations omit prior scores and prior recommendations. All calls ran in separate sessions without tools. The first two readers were asked to consider both a completed draft and a rewrite. The follow-up reader was asked for an independent judgment on the difficult tradeoffs after seeing additional calculations.

| Session | Input | Record |
|---|---|---|
| Claude Opus 5.5 High | All 13 papers in reverse sequence, including appendices, plus the histogram note. 290 pages of text, 13 first-page images, two note pages and the additional evidence sheet. | [Answer](claude.md) · [Receipt](claude-10.json) |
| Codex GPT-6.3 Astra High | Chronological. All nine numbered papers and the note in full, first eight pages of A, B, X and C. 216 pages of text, same 15 images and evidence sheet. | [Answer](codex.md) · [Receipt](codex-11.json) · [Recovery](recovery.json) |
| Claude Opus 5.5 High, second session | Eight main pages of V9, the original TeX of the histogram note, the evidence sheet and the partial-histogram derivation and counts. No other recommendations, session transcripts or preview. | [Questions](second/BRIEF.md) · [Answer](second/claude.md) · [Receipt](second/claude-3.json) |

[First role](ROLE.md) · [First questions](QUESTION.md) · [Additional evidence](EVIDENCE.md) · [Original PDFs and hashes](inputs.json) · [Packet generator](packet.py) · [Shorter Codex packet](short.py) · [Second role](second/ROLE.md) · [Second packet](second/packet.py)

The [original Codex attempt](codex-10.json) was rejected by the CLI before review. Its 1,279,826 characters exceeded the 1,048,576 character limit. The successful 994,103-character request omitted 74 pages of back matter from the four earliest manuscripts and explicitly described the change. The Codex CLI exited successfully. While saving its answer the local wrapper hit the storage quota, so its unedited receipt says failed. The log contained a single complete final-answer event followed by turn completion. The saved answer is that full text with a terminal newline. The separate recovery receipt records the SHA-256 of the private log and the answer. No additional Codex answer was solicited. The same local log is checked if present.

The two comparison calls used attempt labels 10 and 11 to keep local logs separate from earlier historical comparisons. These are identifiers, not the number of reviews. The [first follow-up call](second/claude-1.json) and its [identical retry](second/claude-2.json) ended without answers. Both receipts end at sent. Those [longer questions](second/QUESTION.md) included appendices and the additional F2 loss breakdown. The last attempt used the focused question and main pages described above with the same role, model and effort. The follow-up was given neither first comparison. Only that session saw the partial-disclosure calculations. It is another perspective from the same model. None of these readers reviewed the proposed two-page excerpt. No reviewer executed the code.

## Offline checks

From the repository root the following commands rebuild requests locally, verify the source PDF, text, image and advice hashes and check the counts. The source images require Poppler with matching rendering. The preview uses the existing V9 figure, copied exactly from the output of paper/ranking-proof/display.py.

~~~bash
cd reviews/rank2/editorial-v10
python3 -B verify.py
python3 -B check_partial.py
python3 -B losses.py
bash build.sh
~~~

The [partial results](partial.md) use the same 16 panels, 515 omissions, scores, bands, weights and stored coefficients as the preceding studies. The [first verifier](prefix.py) replaces each unrevealed histogram tail by the adjacent counts bracketing its mean. The [second](check_partial.py) bounds its contribution by a straight line above the residual sums. Both use exact arithmetic. Neither fits a curve, reruns a benchmark or optimizes the partial bounds. These are post hoc analyses. The archived prompt half-widths are estimates. The [prior checks](../practical-v9/README.md) separately verify the feasible alternatives for the full histogram.
