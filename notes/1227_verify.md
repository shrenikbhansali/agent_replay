# Mistral Small 24B tokenizer preflight

24 December 2026 UTC · [Amendment](1227_pre.md) · [Public counts and digests](../results/program/1227/reference.json)

CPU job 7945469 re-rendered all six histories at the first seed and every deployment interface for [1223](1223_pre.md). The comparison intercepts the exact strings presented to the fast tokenizer, including control tokens, before any round trip. The independent implementation used the release's v7 base64 byte ranks, pattern and special-token offset, with the same bundled special-token map. Runtime versions were Transformers 4.57.6, tokenizers 0.22.2 and tiktoken 0.12.0.

| Input | Renderings | Disagreements with direct BPE before | After |
|---|---:|---:|---:|
| Three source histories, prompts and completions | 18,432 | 0 | 0 |
| Three order histories, prompts and completions | 35,568 | 0 | 0 |
| Spider | 12,408 | 0 | 0 |
| BIRD | 18,408 | 36 | 0 |
| GSM8K | 522 | 0 | 0 |
| SVAMP | 252 | 0 | 0 |
| Total | 85,590 | 36 | 0 |

All 35,075,222 token positions matched the reference after correction. Counts include repeated renderings, and the SQL inputs include those constructed before taking the conflict subset. In BIRD there were three discrepancies per full 1,534-question rendering. These counts give no estimate of how many student decisions would change. The paired tests use the corrected worker throughout. Study 1223's other three families are unchanged.
