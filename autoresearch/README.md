# Autoresearch for an ACL paper

**Start here.** This package turns one submission, its draft history and the
research record into two independent ACL/ARR reviews, two historical assessments
and one anonymous synthesis. The strategist aims for a complete paper worth
championing for an ACL oral or Outstanding/Best Paper award. It can recommend a
rewrite on the evidence already in hand or propose a practical Slurm
experimental program for Antigravity.

The live command **stops after strategy**. It launches no experiments and edits
no manuscript. The later stages are supplied for integration and have been
tested with mock tools. For a quick setup by an agent in the new repository,
give it [PORTING_PROMPT.md](PORTING_PROMPT.md). For manual setup, follow the
steps below. [RUNBOOK.md](RUNBOOK.md) covers the boundaries, retries and handoff.

## 1. Install from a cluster terminal

Start at the **root of the target Git repository**, with at least one commit.
Use Linux, Python 3.11 or newer, Git, Poppler (`pdfinfo` and `pdftotext`),
Bubblewrap with user namespaces, and authenticated Claude Code and Codex CLIs.
The scripts use the Python standard library. The offline suite needs pytest
and a system `/usr/bin/python3` for mock executables. Use a project virtual
environment where `python` selects the right version.

```bash
python --version
python -m pytest -q autoresearch/tests
```

All configured paths in `autoresearch/config.toml` are repository-relative so
the loop runs identically in any clone of this repository on the Slurm cluster.
Tests use synthetic data and fake model and scheduler commands. No model login
or GPU is required for those tests.

## 2. Repository configuration

In this repository, earlier manuscripts live under `paper/` (`replay/`,
`verified/`, `assistance/`, `selection/`, `v2/`), reviews live under `reviews/`,
and verified summaries live under `results/` and `paper/v3/`. Every input in
`autoresearch/config.toml` is an explicit repository-relative path. Choose
manuscripts deliberately: a PDF containing advice (such as
`reviews/checkin1/Replay_Research_Plan.pdf`) belongs in `optional_feedback`, not
`previous_pdfs`. Keep drafts ordered from oldest to newest.

For re-initializing or adding a new edition, `port.py init` pins the current PDF
by SHA-256, checks PDFs with Poppler, and rejects duplicate manuscript bytes.
`strategy.named_results` maps repository-relative JSON summaries with shared
basenames (such as `results/oral/<study>/summary.json`) to unique names under
`evidence/`.

Keep [PLANNING_CONTEXT.md](PLANNING_CONTEXT.md) updated with definitions,
matched comparisons, what actually ran, and measured Slurm timings. Keep
private raw examples, sealed tests, credentials, weights and generations outside
the packet. [THESIS.md](THESIS.md) belongs to the PI. [LEDGER.md](LEDGER.md)
starts empty. The internal prompts target ACL (via ARR) on the shared H100/H200
Slurm cluster, with no reserved capacity or fixed spending split.

## 3. Check the inputs and prompts offline

```bash
python autoresearch/port.py check
preview=$(python autoresearch/ar.py prompts 1)
cat "$preview/manifest.json"
less "$preview/acl_reviewer.md" "$preview/history_reviewer.md" "$preview/strategist.md"
python autoresearch/ar.py status 1
```

`port.py check --inputs-only` skips Git and CLI version checks. The full
check inspects file selection and installed review versions without sending
a model request. Check the title and anonymity in the PDF itself. Review
the selected files before sharing them with model providers. The runner
does not scrub PDF contents or metadata. Commit the adapted scripts,
configuration, prompts and templates in the destination's private repository.

## 4. Start or resume round 1

The following command makes real model calls. Use it when review is authorized
and the CLIs are logged in. A persistent SSH session such as `tmux` is helpful.

```bash
python autoresearch/ar.py round 1
python autoresearch/ar.py status 1
cat autoresearch/rounds/round-001/strategy/gate.md
```

| Role | Default model and effort | Files the role receives |
| --- | --- | --- |
| Two [ACL/ARR reviewers](prompts/reviewers/acl_reviewer.md) | Opus 5.5 xhigh, Astra 6.3 xhigh | Current anonymous PDF only |
| Two [history reviewers](prompts/reviewers/history_reviewer.md) | Opus 5.5 xhigh, Astra 6.3 xhigh | Current PDF and earlier manuscripts only |
| [Strategist](prompts/strategist.md) | Astra 6.3 xhigh | Four anonymized reports, all PDFs, selected check-in advice and evidence |

Read `strategy/gate.md` for the shared takeaway paragraph, recommendation and
limits. `plan.md` opens with `Why this question matters` and `What readers
should remember`, compares the competing papers, traces early drafts in
`Editorial direction` (citing at least one draft from the first half, rounded
up, of `history.previous_pdfs`), checks the literature, separates scientific
priority from execution order, and explains the decision.
`handoff.md` gives the proposed protocol or a rewrite-only route.
`writer_brief.md` (prefixed with the shared takeaway paragraph) and
`evidence_guide.md` are for a fresh writer. `ledger_entry.md` is a proposed
entry for the research record. These files all live under
`autoresearch/rounds/round-001/strategy/`. Strategy allows up to two hours per
attempt (`strategy_timeout_seconds = 7200`); other calls keep the 30-minute
limit. Every role runs with `xhigh` reasoning effort, and
[editorial judgment](prompts/shared/editorial_judgment.md) is shared only across
`history_reviewer`, `strategist`, and `writer` (never the blind ACL/ARR role).

For a later review preserve this edition, point the configuration at a new
PDF and hash, append the previous PDF to the history, refresh the evidence
and run the checks again. Use the next unused round number. Earlier advice
enters only through explicitly selected feedback. No previous round is loaded
implicitly. See the [runbook](RUNBOOK.md) for the separate execution stages.
