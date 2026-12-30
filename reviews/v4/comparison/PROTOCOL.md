# Four-manuscript comparison

Each reviewer read four anonymized ACL manuscripts together in one fresh session. The [instructions](ROLE.md) and [request](REQUEST.md) ask for a strict ordering, two within-topic decisions, one choice for submission as written, and a separate judgment about further research. The purpose is to resolve ties in the [earlier independent first reads](../extensions/README.md). The comparison leaves those scores unchanged.

| Label | Manuscript | Version | Pages | Review copy |
|---|---|---|---:|---|
| A | Every Ranking from the Same Answers | Expanded | 23 | [PDF](../extensions/ranking/anonymous.pdf) |
| B | One Token of Training Credit | Original | 29 | [Original review archive](../submissions.zip), `branch/paper.pdf` |
| C | Every Ranking from the Same Answers | Original | 21 | [Original review archive](../submissions.zip), `matching/paper.pdf` |
| D | One Token of Training Credit | Expanded | 35 | [PDF](../extensions/training/anonymous.pdf) |

The labels were assigned before asking either reviewer. Codex read A, B, C, D. Claude read D, C, B, A. Reversing the order places each version first in its pair once. The table above was withheld. Reviewers could infer which papers were related and might guess their chronology from the text. The comparison does not estimate order effects.

The inputs were the complete text of all 108 pages plus the first eight pages of each paper rendered as 32 JPEG images. The renderings were scaled to 1,000 pixels on the long side for this joint comparison. The source PDFs and extracted text were verified against [the first-read digests](../packet.py). Each reviewer received a separate ephemeral session with replacement instructions. No version labels, earlier reviews, score target, author replies, post-review analyses, code or artifact supplements were included. These are simulated editorial judgments.

- Codex CLI 0.177.4 used `gpt-6.3-astra` with extra-high effort in an isolated directory with web search disabled.
- Claude Code 2.1.352 used `claude-opus-5-5` at high effort in an isolated directory with tools disabled.

[Manifest](manifest.json) records the input hashes. To recreate the offline packets from the repository root with Python and Poppler, run the following commands. The destination must be new.

~~~bash
workspace="$(mktemp -d)"
python3 reviews/v4/comparison/packet_four.py "$workspace/packets"
~~~

The [builder](packet_four.py) computes the document, image and text digests. The archived manifest also records the model, effort and standard-input digest from each invocation. Both inputs were independently rebuilt with the [review command builder](../review_cli.py) and matched byte for byte. No live session is started by these reconstruction commands.
