# Recompute the public-list outcomes

Unpack in an empty directory. With Python 3 and NumPy, use `python3 public_checks.py` to check the archive and reconstruct the contrasts. To save tables and per-fit results, use `python3 public_checks.py --out recovered.json`. The output path must be new.

The primary sample has 640 problems. Each array keeps both extreme displays and the recorded order on the same row. The last axis is first, last, original. The first axis is the paired fit. Only the unadapted model uses one fit. The `rational` mask selects 341 problems with numeric keys and parseable candidates whose passing indices agree with the original screen. Use `strict` only on these problems. It can also be nonzero elsewhere if a model and key parse even though some other proposal does not. All fields except response length and the mask are binary. Scores refer to the freely generated response under each display.

* `pass` and `strict` give answer success under the main and exact numerical checks.
* `missing` and `capped` flag a missing answer or failure to terminate.
* `any_copy` and `winner_copy` require exact text after stripping boundary whitespace. The other indicators `copy` and `number` compare the answer with the proposal at the opposite end of an extreme display. Both are zero placeholders on the original display.
* `length` gives generated tokens. Traces, prompts, model outputs and reference answers are excluded.

The reported effect uses the difference in accuracy between moving the single passing proposal to the first and last positions. Compare Logged and Draw or Restore and Whole by subtracting their differences. The deliberately extreme Early versus Late comparison divides this subtraction by two. The two conventions use different scales.

To replay the intervention on the passing positions, supply `Reflect` in place of `Logged` to the writer's training command for each seed. The call to `mirror.paired` checks the original shuffled examples, then reverses only the order of the passing solutions within their original slots. Each complete supervised reply stays unchanged. The file `pass_order.json` gives the fixed order and token digests. Use `public_checks.py` to read the released scores, which include a separate contrast for the 501 two-candidate test lists and 139 longer ones. This contrast uses the full difference in order gaps. Labels named `Draw` in the earlier protocol denote the single-label intervention. They remain a distinct fit.

These files support reanalysis with matched questions, displays and fits. To check the underlying examples and prompt construction, follow the original data and training instructions below. That path uses local copies of the public resources.
