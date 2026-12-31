# One submission slot, two research directions

31 December 2026 at 18:54 UTC. Two fresh, isolated editorial comparisons. Both critics received both frozen manuscripts and a short memo of results obtained since those reviews. No reviewer received previous scores, author identities, another reviewer's advice or a request for a new numerical rating.

| Comparison | Preferred as submitted | Preferred for future research |
|---|---|---|
| [Codex High](codex.md) | Expanded *Every Ranking*, narrowly | What information suffices to certify a deployment decision? |
| [Claude Opus 5.5 High](claude.md) | *What Can a Reward Model Leaderboard Certify About Best-of-K?* | Identification and certification of best-of-K |

The [joint question](QUESTION.md) asked readers to disregard [later results](UPDATES.md) for the frozen submission decision, then take them into account for the research decision. Readers saw the memo in a single packet, so this separation could be imperfect. Both propose using the ranking example to motivate the reporting problem. Claude explicitly recommends dropping the long GPQA appendix and six-judge study from that paper. Codex would give the real rematching experiment more space. Both would keep the identification result and a practical audit.

These judgments carry no new overall score. They leave the independent first reads unchanged. The updates noted an outstanding 42 vs 43 replacements question. Subsequent [exact enumeration](../../../rank2/reverse_tight.md) resolved it at 43.

## Inputs and reproduction

Label A was [the best-of-K manuscript](../../../paper/ranking-reports/paper.pdf), B [the expanded original](../../v4/extensions/ranking/anonymous.pdf). The [builder](packet.py) pins their SHA-256 hashes, extracts all text, renders both sets of eight main pages and provides the [same role instructions](ROLE.md). Codex saw A then B. Claude saw B then A. Readers saw the supplement in the same order. Each was given the two papers and images without code. The comparison tests no general order effect or human reviewer consensus.

From the repository root, run `python3 -B reviews/rank2/comparison/packet.py NEW_DIRECTORY` to reconstruct the inputs, with matching Poppler versions for exact image hashes. The [Codex manifest](codex-1.json) and [Claude manifest](claude-1.json) cover the role, request, page hashes, response and tools. The one-shot wrapper was [rank2/review.py](../../../rank2/review.py). The two initial reviews of each paper remain separate. The first attempt to create local packets used a too-short prefix for the anonymity check. It stopped before any model request. The final version checked the first 200 characters and both input PDF hashes.
