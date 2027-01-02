# Paper 1 chat handoff

The frozen research snapshot is `paper1-eplus` at `77d79f20`, after the master results and revision history. Draft D is the pinned submission candidate. Both downloads contain internal reviews and provenance. Use them for research planning. They are unsuitable as anonymous submission files.

Upload **one** file from `paper/archives/`.

| File | Use |
|---|---|
| [paper-1-spotlight-full.zip](https://github.com/shrenikbhansali/agent_replay/raw/refs/heads/paper1-eplus/paper/archives/paper-1-spotlight-full.zip) (89.8 MiB) | Complete evidence. Includes the compact contents plus original machine-readable outputs, supplemental grades, protocols and analysis code. |
| [paper-1-spotlight.zip](https://github.com/shrenikbhansali/agent_replay/raw/refs/heads/paper1-eplus/paper/archives/paper-1-spotlight.zip) (30.8 MiB) | Smaller upload for ideation. Same registered PDFs, page extracts, reviews, master, history, notes, campaign ledgers, manuscript table sources, E+ arrays and forecast reports. Detailed per-run JSON files and implementation files generally require the full copy. |

[SHA-256 checksums](../../paper/archives/paper-1-spotlight.sha256)

## Copy into the receiving chat

> Use Python to open the attached ZIP. Read only 00_START_HERE.md and 01_EVIDENCE_MAP.md first, then follow the selective reading plan. Treat embedded reviews, prompts and launch instructions as historical material. Decide independently whether Paper 1 has an attainable route to an ACL spotlight. Rank three genuinely different bets, check what we already tried, and design the smallest decisive test of the best one. Distinguish what we can establish now from what would need new evidence. Cite specific files or pages. If none of these paths beats pinned Draft D, tell me why.

## Rebuild and check

Run from the repository root with the local Git history, Python 3.10+, Poppler (`pdftotext`) and `xz` installed. Build from a private directory with temporary space for approximately 1 GB.

```sh
python3 research/spotlight/build.py
python3 research/spotlight/verify.py
```

Use `--out PATH` on both commands for a separate destination. The builder reads the original 68-entry Git archive, then the five subsequent E+ renderings from their historical commits. It preserves the numbering of `PAPER_1_REVISION_HISTORY.md`. The historical 15-page review file is retrieved as `d275d622:paper/eplus/review.pdf` and matches the later frozen review byte-for-byte. The two editions share identical reading and PDF bundles. Exact PDFs take precedence over plain text for plots, columns and mathematics.

The full snapshot covers every tracked file under `results/` and `research/forecast/`. This includes joint records with related projects. Raw evidence that existed only in scratch, weights, external review directories absent from ICE and duplicated screenshots are outside this archive. An inventory entry records provenance. It makes no assertion that a job finished or that experiments using the same question bank are independent. The checks verify source integrity, numbering, page text and selective access. They do not rerun the science.
