# Public command choices that fit in one model token

20 December. [Tokenizer test](../src/alphabet517.py) · [label codes](../results/program/517/alphabet.json) · [log](../logs/ed-alphabet517-7845718.log). All 26 uppercase letters and 217 two-letter codes are single assistant continuation tokens for OLMo 2 Instruct 1B, 7B and 13B and Zephyr 7B. Verified for four messages, the exact chat-template suffix from the grid actor and each model's local tokenizer. Each model has one distinct token per string. Check the suffix again for new templates.

This allows us to include the entire admissible list, with choices relabeled reproducibly from observed text. A single-token menu alters the task. Sequence generation with invalid actions charged remains a separate baseline. Report menu size and any failed coverage check. The alphabetical order and token-frequency biases matter, so avoid giving different arbitrary relabelings to conditions at the same public history.
