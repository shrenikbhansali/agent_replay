# Restoring exact training-game translations

20 December. [Plan](512_pre.md) · [compiler](../src/cache512.py) · [restorer](../src/restore512.py) · [private index](../results/program/512/tasks.json) · [verification](../results/program/512/verified.json).

The 3,553 training games have 3,553 different domain and problem pairs. Store both original and optimized translator outputs, compressed, with their input and parsed field digests. The 14 local databases total 306,741,248 bytes. In CPU job 7845558 the compilation step took 187.6 seconds on 14 cores. Setup was tested first on eight fixtures in job 7845554. Neither cache nor game data is part of the policy.

In 7845642 all 48 fixtures matched the [original game](509_results.md) across the initial text, menu and 576 commands, including the deliberately invalid ones. The 192 translator invocations took 2.04 seconds in total. Median load plus reset was 0.399 s and median 12-step wall time was 1.196 s. The previous [12-game profile](../results/program/509/profile512.json) measured 1.607 s and 1.170 s on a smaller sample with a different action sequence. The cache reduces setup cost. Command processing still dominates long interactions. Full verifier wall time was 83.1 s.

The cache is simulator-internal. Only the native text and allowed action strings may reach a reader, plus the terminal outcome when the game ends. Keep all later uses contingent on the pinned inputs and field checks. Fall back to the original native implementation for other games.
