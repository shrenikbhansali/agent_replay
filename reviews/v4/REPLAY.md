# Replay a frozen review

These are the anonymous long-paper drafts as of the initial reviews, before the revisions informed by the discussions. The only model inputs are the replacement reviewer instructions, eight page images and the request with the full paper text. The packet includes the original PDF to let a person inspect the source of the text. No other review, repository, account, or generated program is included.

Use Python 3.10+ from a fresh directory containing the extracted files. The following checks are entirely offline.

~~~bash
python3 review_cli.py claude branch branch
python3 review_cli.py claude matching matching
~~~

A live call uses a separately installed, signed-in Claude Code or Codex CLI. This sends the review request to the selected service and can incur charges. For each call, the CLI must already have access to the requested model. The Claude review uses [Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview) with high effort. The script pins the model, replaces the system prompt, disables tools, and checks the model reported at initialization and completion. Use `--cli` to provide its path if it is outside PATH. No credentials belong in this directory. For example, to request a single initial review of either paper using the Claude Code system prompt replacement option, run the corresponding command.

~~~bash
python3 review_cli.py claude branch branch --submit --out branch-initial.md
python3 review_cli.py claude matching matching --submit --out matching-initial.md
~~~

Substitute `codex` to use Codex with the equivalent reviewer instructions and a separate output file. For the subsequent discussion, read the returned review, prepare an answer to its specific questions, and supply the same reviewer's own initial evaluation and the answer.

~~~bash
python3 review_cli.py claude branch branch --prior branch-initial.md --reply authors-branch.md --submit --out branch-followup.md
~~~

Each invocation checks the original PDF, request and rendered-image digests. It starts a new invocation in a temporary directory containing the selected paper input alone. It refuses to overwrite an earlier review. A successful model response is still a simulation and must be evaluated against the manuscript and evidence.
