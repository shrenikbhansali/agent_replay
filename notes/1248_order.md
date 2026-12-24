# Retain the BFCL descriptor order used to freeze the prompts

Study 1248 implementation log · 24 December 2026 UTC · [Protocol](1248_pre.md) · [Verified input hashes](../results/program/1248/population.json)

The first two proposal jobs, 7952050 and 7952054, stopped before BFCL generation on the prompt hash assertion. Each wrote an ungraded API-Bank output stream. Neither has a complete record or a verifier. We exclude both jobs in their entirety. No outcome was inspected.

The preflight builds each prompt by serializing the descriptor from the wheel in its original key order. Our general JSON writer sorts keys recursively. After reloading the private file, all 600 BFCL descriptors compare equal as dictionaries, but **all 600** differ when serialized as prompt text. The API instructions are strings and retain their bytes. This explains the stop.

[The corrected worker](../src/ordered1248.py) reads the original BFCL questions and tools from the same pinned wheel. It requires equality with the frozen input dictionary, restores the original order for rendering and keeps the original token-hash assertion for every prompt. A CPU run independently checks both tokenizers. Repeat the complete proposal pair and all later reader and scoring jobs through that worker, including both API runs. Neither the protocol, eligibility criteria, evaluator nor any registered token hash changes.
