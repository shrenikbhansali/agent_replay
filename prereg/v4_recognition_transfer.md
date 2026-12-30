# Development prediction from equal-answer cases to public mistakes

30 December UTC. Post hoc hypothesis from D0 after the [public intervention](v4_recognition_public_choice.md) was submitted, before its model outcomes were inspected. At 06:33:33 UTC all ten crossed score jobs were pending. This is a dated research prediction on an exploratory panel, without independent confirmatory status.

**Observation.** On distinct, finished, parseable, both-correct training pairs, conventional first choice is 97–99% on D0's crossed subset for all three collectors. With printed numbers reversed, first choice is 75.5/76.3% for Mistral Small 24B, 3.2/2.5% for OLMo 3.1 32B, and 59.7/65.1% for Qwen3-14B. These data observe no selection errors by construction. Teacher scores on D0 conflicts are also already available. No teacher was chosen on this result.

**Prediction.** On the 512 public single-success pairs, define the ordinary gap as accuracy when the passing answer is first minus accuracy when it is second, averaging over the two orders. Define the reversed-number gap the same way with labels 2 then 1. Using the registered legal suffix, predict

| Collector | Ordinary gap | Reversed-number gap |
|---|---|---|
| Mistral Small 24B | positive | positive |
| OLMo 3.1 32B | positive | negative |
| Qwen3-14B | positive | positive |

Require the point directions separately. Report all six 90% paired intervals. Predict the ordering of the reversed gaps as Mistral > Qwen > OLMo. A reversal within OLMo paired with a positive reversed gap in Mistral is the central contrast. Call the full prediction successful only with all six signs and the ordering. Check sensitivity to scoring one token with and without the legal-choice constraint. Do not port these predictions to the smaller readers. No claim of reliable model-level prediction from only three collectors.

**Quantitative stress test.** Suppose selection on a conflict sometimes follows content invariantly, and otherwise uses the same mixture of structural cues as on the ties. Then the ordinary and reversed gaps scale by a common factor. Given the observed *ordinary* public gap, predict the reversed public gap by multiplying by the ratio of reversed to ordinary signed tie preferences (each twice the physical-first rate minus one, averaged across the two D0 banks with equal weights). Compare absolute errors to predicting unchanged, sign-flipped, and zero gap. This is a conditional prediction using the ordinary presentation as calibration. A different scale across mappings, corrective reasoning, or a reversal of a cue can break it. Shared questions across views and D0 banks preclude interpreting them as independent trials. A directional result without the magnitude result does not establish this mixture.
