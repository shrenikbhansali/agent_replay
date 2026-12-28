# Are the same reversals visible with more precise logits?

**28 December 2026, 20:13 UTC.** Response to the first [anonymous reviews](../reviews/v4/shuffle) of [the shuffling draft](../paper/shuffle/shuffle.pdf) at 971e3299. The bfloat16 numbers and all tie bounds on these four question sets are known. No results from this precision study have been measured. This checks scoring sensitivity on existing questions. It is not a new benchmark replication.

## Measure

Reprocess the complete four initial tests with the original input tokens, position IDs, masking, batch plan and models. Begin with the original six checkpoints. Extend to the ten-model field where possible. Keep the bfloat16 model body, including the last hidden state, for the direct matched comparison. Convert that hidden state and the output weights to float32, apply the final projection in float32, and retain single precision output logits without rounding back to bfloat16. Disable TF32 for the projection. Check that the output head is a dense linear map, and that it receives the expected hidden state, using independent single-input checks. Preserve any architectural scalar adjustments after this projection. Archive hashes and answer metadata separately. Record full test tie counts, changed predictions, changed correctness, and changes on orders with and without prior ties. Do not describe this as an entirely float32 forward pass.

This directly addresses final logit rounding, not the effect of earlier low-precision layers. Separate native logit differences from changes in choice. Follow up with other precision settings only as additional checks.

## Compare

No new model selection. The designated model remains Mistral Small 24B. Under the original rule with fixed probability two thirds compute (i) distributions constructed from the new full-precision head responses and graded on them, (ii) distributions frozen on the original responses but used for scoring with the new head, and (iii) independent uniform draws with the new responses. Repeat the exact tests of a unique mean leader strictly above Mistral, an independent upper bound below 10% and a coordinated strict-first lower bound above 50%. Use all questions, the text filter, and the joint no-tie plus text filter. The main checks are the complete six-model ARC-Challenge, OpenBookQA and subject-balanced MMLU sets. To headline the MMLU result as robust to scoring resolution require success on both (i) and (ii) on the six-model full panel, separately reporting both filtered results and any residual ties. Keep six-model CSQA and all ten-model results even on failures.

Recompute the two-recheck test power under the new procedure and in transfer from old sampling to new answers. Report numerical sensitivity where comparable. Use the same population for the main before-and-after comparison. Retain the original arbitrary tie-resolution bounds as a stronger statement where they apply.
