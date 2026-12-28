# Handoff for Codex in the destination repository

Copy the text below into a new session at the root of the other project.
Include the location of `checkin/` if it is outside the checkout.

---

Adapt the extracted `autoresearch/` package to this project. Read the repository
instructions, `autoresearch/README.md` and `autoresearch/RUNBOOK.md` first.
This is an offline setup task. Leave research code, evaluation, data,
the paper and all prior work unchanged. Do not make live model calls, submit
jobs, run experiments or spend GPU time during setup.

Our goal is an ACL paper a reviewer would champion for an oral presentation or
an Outstanding/Best Paper award.
We previously used chat for reviews and historical analysis, Codex for synthesis
and handoff, and Antigravity for experiments. Preserve the current prompts,
model settings, information boundaries and review-only stop. Each round
should seek the strongest complete submission. Preserve ambitious directions
when one experiment fails. Reward a useful finding, a real change in practice,
or a method that beats a credible alternative. Keep costs realistic on a shared
cluster. No spending target or allocation split is preset.

1. Identify the current anonymous PDF by title and version, its source and build
   method. Look in `reviews/` and repository decision memos for older manuscripts,
   reviews, directions and analysis. Distinguish parallel drafts and advice PDFs. Ask me only if the
   edition, selection rights or another substantive decision is ambiguous.
2. Run the included mock tests. Use `port.py init` to create `config.toml`
   or inspect the existing file first. Order earlier manuscripts deliberately.
   Keep feedback, verification and result tables out of both reviewer roles.
   Include selected check-in advice and the most informative scored tables,
   definitions, contrary results, dated decisions and existing verification
   records for the strategist. Never include raw or sealed test data.
3. Fill `PLANNING_CONTEXT.md` from this project. Give neutral file names,
   units, denominators, paired comparisons, which claims were superseded
   and which earlier proposals actually ran. Give measured hardware timings
   where available. Preserve existing test restrictions, allocation rules,
   stop markers and the PI's ownership of `THESIS.md`. Leave unknowns visible.
4. Run `port.py check` and preview round 1. Inspect the four reviewer input
   lists and matching system prompts. Confirm the blind ACL/ARR role receives
   only the current PDF, each history role gets only manuscript PDFs, and
   strategy requires four anonymized reports. Check the CLI help and versions
   before changing a version pin. Never weaken isolation to pass a check.
5. Report the chosen edition and hash, included and omitted inputs, tests,
   assumptions and remaining issues. Show the exact live command for this
   checkout. Stop before running it unless I have authorized a live review.
   A live review ends after strategy. Treat subsequent execution and
   manuscript work as a separate deployment.
