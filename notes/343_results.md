# Execution compatibility

[Protocol](343_database_pre.md) · [Verifier](../src/labcheck.py) · [Output](../logs/ed-compat343-7804734.log) · [Benchmark](https://arxiv.org/abs/2505.11942)

350 official read-only reference programs were executed in fresh in-memory SQLite databases. Every reference ran. The supplied direct answer agreed on 273 tasks with strict sequence comparison, on 337 with multiset comparison throughout, and on 330 if the reference program contains ORDER BY as the condition for strict sequence comparison. This last rule matched 160 of the 172 ordered cases and 170 of the 178 other cases. Seven ordered cases had the right rows in a different order. Thirteen cases had different values or multiplicities even ignoring order. No manual removal based on program semantics or model behavior.

Freeze the 330 compatible cases under that last rule as the primary **adapted execution** set. Score the remaining 20 and the union of 350 using the same rule and supplied direct answers as sensitivity checks. UID list determined by [reference audit](../results/skills/lab/reference343.json), SHA256 c46d887568dfa8b80ee51eac4b249bac82df994a9092b571b7497de5e657d7c0. All public prompts are generated on all 350 without showing the compatibility decision. Column order matters, as do duplicates. Retain the official numeric tolerance. A blank, unexecutable, unsupported, constant or over-budget query scores zero. No model result has been measured. We are adapting a text answer benchmark to offline query submission. No claim about comparative performance on the original benchmark.

Exploration jobs 7804604, 7804612 (syntax error before reading), 7804615 and 7804734. No training data are drawn from the 350 in this test.
