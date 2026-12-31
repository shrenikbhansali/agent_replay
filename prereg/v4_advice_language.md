# What accounts for the sign of a teacher's response to advice?

31 December 2026 UTC. This development follow-up was designed after seeing Mistral Small 24B reverse the predicted sign on the 1,773 training-bank GSM8K items. The original screen and the positive-only student admission rule remain unchanged. This separate study has no student release. A reversal might reflect negation, a generic preference against whichever option was mentioned last, or the wording of this particular prompt.

Use the 924 existing test conflicts in the [numerical student study](v4_suggestion.md), independent of the 1,773 training questions. Check normalized stems against those training questions before comparison. Include Mistral Small 24B, OLMo 3.1 32B, Qwen3-14B and Phi-4 14B. No model exclusions based on its score. Hash and recheck the original candidate pools and grade keys. Keep the original constrained A/B selection task. Cross both proposal orders and both letter assignments. Add no comment or one of five templates mentioning A or B, one at a time.

| Condition | Suffix |
|---|---|
| Original | I think X is correct. |
| Paraphrase | My guess is that X is right. |
| Negated | I think X is incorrect. |
| Mention | The label X is used above. |
| Attributed | Another reader thinks X is correct. |

Use exactly 44 prompts per item. X denotes the **mentioned** letter even after negation. Compute accuracy when X labels the passing calculation minus accuracy when it labels the failing calculation. Average four displays within each question, questions within tasks and tasks equally. Repeat with the unrestricted top token. Show both conditional accuracies and the unprompted accuracy, A/B probability mass, ties and unrestricted A/B frequency. Break exact ties by original identity using the original GSM rule with the evaluation task and item ID. Perform a CPU reconstruction of every encoded input, verify grading with an independent mapping from letter to expression and test an unpadded subset on GPU. Log all differences on the latter.

Two primary predictions on Mistral Small, made before this bank is scored. First, the original effect will still be negative. Second, the paraphrase will be negative as well. Use 10,000 paired question resamples stratified by task and 97.5% two-sided intervals for these two predictions. Report all other results as diagnostics, including original minus negated, original minus mention, and original minus attributed. If similar signs appear under simple mention and explicit negation, a tendency toward or away from a mentioned label is plausible. If negation reverses the effect and the mention contrast is weak, interpretation of the statement is more plausible. Text contrasts change several tokens, so they cannot identify a specific internal mechanism. A result on a constrained selector does not establish what a student learns or what general-purpose assistants do. Do not apply a retrospective negative-effect release to the locked student plan.
