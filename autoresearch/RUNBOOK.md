# How the loop works

## What changes from the chat workflow

| Previous step | Current procedure |
| --- | --- |
| Ask chat for an ACL/ARR review and a score | Two independent fresh sessions review only the current PDF. Each gives ARR Soundness (1–5), Excitement (1–5), Overall Assessment (1–5, half-points permitted) and Confidence (1–5). |
| Attach older manuscripts and ask what was lost | Two different sessions assess the new PDF first and then compare every earlier manuscript. They identify lost ideas, the closest work described in the PDFs, and what would matter for distinction. |
| Give Codex all the reviews, research directions and results | A fresh strategist sees four anonymous reports, old feedback, the manuscripts and selected evidence. It compares the best paper possible today with a stronger discovery or practical method. |
| Ask whether more experiments would change the paper | The strategist weighs the credible alternatives, contrary evidence, independent units, actual costs, and what a reader could do differently. It chooses one mode. |
| Hand off to Antigravity or ask for a rewrite | The recommendation produces a concrete protocol, an existing-evidence writing assignment, and a separate guide to the underlying evidence. Execution is a later deployment. |

A historical reviewer can value a bold question while rejecting an old claim.
A null result can redirect a branch without retiring the question. The
strategist should be able to explain which claims require new evidence and
which can be recovered by a stronger argument or figure. Check that the
program addresses the claims a reader cares about. The gate is a summary of
the team's judgment. It does not certify the science or authorize execution.

## Editable system prompts

Edit files under [prompts/](prompts/). Rebuild previews with
`python autoresearch/ar.py prompts N`. Each preview includes the complete
assembled text and a manifest of file hashes and modes. The short
[constitution](prompts/shared/research_constitution.md) is shared. The
[internal goals](prompts/shared/research_goals.md) are excluded from the
standalone ACL/ARR role. The
[editorial judgment prompt](prompts/shared/editorial_judgment.md) is included
only in the history reviewer, strategist, and writer prompts. Both families use
the same bytes and task for a given role. Reviewers get no instructions from
the target repository.

| Role | How instructions are applied |
| --- | --- |
| [ACL/ARR](prompts/reviewers/acl_reviewer.md), [history](prompts/reviewers/history_reviewer.md) | Replace the coding prompt with the assembled file on each CLI |
| [Strategist](prompts/strategist.md) | Replace the Codex base instructions |
| [Auditor](prompts/auditor.md) | Antigravity agent with default components excluded, or Codex replacement if the agy executable is absent |
| [Experimenter](prompts/experimenter.md) | Extend the Antigravity defaults with a workspace agent |
| [Writer](prompts/writer.md) | Extend Codex defaults with developer instructions in a fresh session |
| [Orchestrator](prompts/orchestrator.md) | Intended to extend Codex. The review command uses a deterministic Python coordinator. An unattended Codex launcher is still pending. |

The runtime tasks are in `pipeline.py` and `execution.py`. If you change a
required heading, score field, output delimiter or mode, update `contracts.py`
and the tests together. After changes to model aliases, CLI versions or
hardware assumptions, review the matching test fixtures as well.

## Inputs, privacy and reproducibility

- The two ACL/ARR sessions see `/work/submission.pdf`. The history sessions
  additionally see `/work/history/draft-01.pdf` and its successors. Each
  report must name all earlier PDFs, state that coverage was complete, and
  cite at least one early draft (the first half of `history.previous_pdfs`,
  rounded up) in its **Editorial direction** section.
  The check validates the report format. It cannot establish depth of reading.
- Claude and Codex run in separate Bubblewrap views. Only the selected
  task files, prompt, system dependencies, tool binary, private working
  space and relevant login are mounted. The CLIs still reach their providers.
  Use material permitted for those providers.
- The strategist cannot start before four validated reports. Its report
  copies are labeled ACL-1, ACL-2, History-1 and History-2, randomly
  ordered independently per role. Provider and model strings are redacted
  from report copies and feedback. Original files, logs, author mapping
  and model settings stay outside the strategy view. Writing style may
  still hint at authorship. Check the selected evidence for identity leaks.
- Advice in `reviews/` and dated decision memos can include reviews, research directions and analysis.
  It gets neutral `feedback/note-NN.txt` names. PDFs are converted with
  `pdftotext`. Check that scans and tables survive conversion or supply
  a reviewed text version. Add the dates and draft IDs to the planning map.
  Send only explicitly chosen scored tables and definitions as evidence.
  The runner checks hashes. A claim still needs scientific verification.
- Only the strategist can use native literature search. The prompt restricts
  queries to public concepts and published titles. There is no automatic
  query filter. Use `web_search = "disabled"` if required for this project.
  Search event counts are recorded in the strategy receipt.
- Keep the project private. Track edited prompts, configuration, approved
  round records, receipts and outputs after checking them for sensitive
  contents. `inputs.json` is the private operator mapping. The ignored
  `snapshot/`, `logs/`, `.scratch/` and `local/` directories stay local.
  Keep a secure copy of the original inputs. A Git checkout alone need
  not contain the original PDFs. The runner also records a local
  `refs/autoresearch/round-NNN` Git reference for each new round.

## Commands and recovery

Run these from the target repository root with the chosen Python environment.
For a persistent terminal, start `tmux new -s autoresearch` and reconnect
with `tmux attach -t autoresearch`. Use either the combined command from the
README or these two stages for the first round.

```bash
python autoresearch/ar.py reviews 1
python autoresearch/ar.py strategy 1
python autoresearch/ar.py status 1
```

The first two commands can send real requests. The final state should be
`gate / review_only_complete`. If an OAuth session expires, refresh the
affected login in the terminal. Let the running process exit, check the
failed attempt under `logs/` and resume with `python autoresearch/ar.py round 1`.
It rechecks the frozen inputs and skips validated outputs. CLI and formatting
failures get one automatic retry. Strategy allows up to two hours per attempt
(`strategy_timeout_seconds = 7200`) for synthesis and literature checks; other
calls keep the 30-minute limit. A partial or modified record requires
inspection. Preserve the original files and avoid changing a frozen prompt,
configuration or evidence record. For a deliberate change use a fresh round.

### Tool compatibility

The source installation used Claude Code 2.1.355, codex-cli 0.177.4 and
Antigravity 1.6.4. The CLIs used native Linux binaries, local CLI logins
and a system with Bubblewrap. A shell wrapper, alternative credential
store or different CLI layout may require adaptation to `isolated.py`.
Never copy credentials into the project or the ZIP.

```bash
claude --help
codex exec --help
agy --help
claude auth status
codex login status
python autoresearch/canary.py
```

The vanilla canary command prints all three versions. Only Claude and Codex
are needed for a review. With all three available and permission for four
tiny real requests, `python autoresearch/canary.py --live` tests that the
prompt controls the reply. It uses a fresh token with no paper content.
The canary shows prompt influence. To check replacement on changed versions,
inspect the requests in a controlled local probe with synthetic inputs.

Claude uses `--system-prompt-file`, `--safe-mode`, `--restricted` and Read.
Codex uses `model_instructions_file`, `--ignore-user-config`, an ephemeral
read-only session and `project_doc_max_bytes=0`. Request checks on the
source installation showed replacement of the normal coding instructions.
Provider and tool metadata can remain. Antigravity's
`excludeDefaultComponents: true` is supported by a behavior check, with
no inspection of the full request. Revalidate on version changes before
updating version pins in `isolated.py` and `execution.py`.

## After the review-only gate

The normal handoff is usable with the existing team. Read the strategy
summary and the first mode in `handoff.md`. Preserve the record for the
next iteration. In a separately authorized campaign, use the following flow.

- **REWRITE_ONLY** uses the existing evidence. Skip jobs. Check the
  evidence against the paper and send the brief, guide, audited evidence
  and drafts to a fresh writer.
- **EXPERIMENTS** sends the selected protocol and any actual allocation
  to the experimenter. Collect every attempt and the resulting evidence.
  Reconsider the story in light of all the outcomes before writing.
- **Both** require an independent audit. A blocking or stale audit stops
  writing. The writer first saves a private synthesis, then produces a new,
  self-contained edition. Preserve the previous source and PDF. In an
  authorized deployment there is no routine human checkpoint before writing.

### Integration notes for the destination developer

`execution.py` implements separate stages under iteration N+1 after strategy N.
The adapters have been exercised with mock tools. They assume Slurm, a
trusted Antigravity installation, Neon xhigh for experiments and audits,
Sol xhigh as the Codex audit fallback, and a new Astra 6.3 xhigh writer.
Real scheduler behavior, permissions and the unattended transition back
to review require site validation. Leave the supplied scope in place for
review. Do not turn on execution just to try the review command.

| Stage for a later authorized iteration K | Behavior |
| --- | --- |
| `experiment launch K` | Records distinct job IDs. Requires the EXPERIMENTS mode, scientific readiness and a real finite allocation. |
| `wait K` | Polls `squeue` once. Repeat with an interval while jobs run. |
| `experiment collect K` | Reconciles results and receipts. New recorded IDs return the iteration to wait. |
| `audit K` | Begins a rewrite-only iteration or checks collected results, changes, evidence and scope. |
| `write K` | Requires a current nonblocking audit, copies a dedicated manuscript source directory, and builds a new `paper/submission/<pdf_name>` (e.g., `upgrade.pdf`). |

The commands are subcommands of `python autoresearch/ar.py`. The review
runner and the enabled full-execution configuration are separate modes.
Use a fresh unused number for later reviews. Do not reuse the execution
directory as a review directory. The full loop does not yet update the
configuration, ledger, edition and next review automatically.

Before any authorized pilot, integrate the project's real stop files and
scheduler policy. The portable defaults check `.runtime/STOP_ALL_EXPERIMENTS.json`
and `autoresearch/STOP`. The allocation for a wave, if granted, belongs
in `.runtime/authorizations/round-NNN.json` with round, authorized,
scientifically_ready, scope, cluster and finite positive max_gpu_hours.
The software cannot enforce GPU-hour limits at the scheduler. Never infer
an allocation from the proposal. Reconcile ambiguous submissions against
receipts before retrying. Verify the exact build command, eight-page main
body assumption and the contents of the self-contained source directory.
The writer copies that directory, so keep it free of unrelated files.
