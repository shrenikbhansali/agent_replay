# Blind review round for the expanded manuscripts

The [source commit](https://github.com/shrenikbhansali/agent_replay/tree/ba4d7bd663d2bd733b7e2c964b5dbec3ddc2d972/paper/extensions) predates all four reviews. The [training](training/anonymous.pdf) and [ranking](ranking/anonymous.pdf) files here switch only the ACL style option from preprint to review. The change adds anonymous line numbering. The reviewed papers are 35 and 23 pages long, respectively. Both include their conclusions and limitations on page eight.

We used the same [reviewer role](../REVIEWER.md), [request](../REQUEST.md), page rendering, manuscript-only protocol and model pair as for the original two reviews. We ran one independent session for each combination of paper and reviewer. The reviewer saw the first eight pages as JPEG images and all pages as extracted text, including the appendices. The reviewer did not see any other manuscript, earlier scores, evaluation targets, author response, internal strategy notes, code, datasets or certificate files. Mathematical notation in the appendix can be imperfect in text extraction.

- Codex CLI 0.177.4 requested `gpt-6.3-astra` at extra-high effort, using `model_instructions_file`, an ephemeral session, a temporary working directory, read-only mode and disabled web search.
- Claude Code 2.1.352 requested `claude-opus-5-5` at high effort with `--system-prompt`, no tools, an isolated temporary directory and no session persistence.

The [training](training/manifest.json) and [ranking](ranking/manifest.json) manifests record the source and input digests. The body and eight rendered pages are identical across providers for a given paper. The standard input differs because Claude receives a single structured message with inline images, while Codex receives the page files separately. The inputs were reconstructed from the archived anonymous PDFs and checked against each invocation.

## Offline check

From the repository root with Python 3 and the same Poppler rendering tools, the following commands reconstruct the packets and validate the PDF, page count, text and image digests. These commands do not start a model.

~~~bash
scratch="$(mktemp -d)"
for name in training ranking; do
    python3 reviews/v4/packet.py render "reviews/v4/extensions/$name/anonymous.pdf" "$scratch/$name" --original "$name"
    for provider in claude codex; do
        python3 reviews/v4/review_cli.py "$provider" "$name" "$scratch/$name"
    done
done
~~~

For typesetting a new anonymous copy use `bash paper/extensions/make.sh review`. This leaves the tracked preprints untouched. The archived PDFs define this round even if the working manuscripts later change.

A rating is a simulated reviewer judgment of that exact submission. Only the first overall score counts toward the two-reader target. A single review per model cannot establish that changing one detail caused a score to move.
