# A learned second call on top of a changing solver

17 December, 10:03 UTC. [Motivation](369_repair_pre.md) · [Matched models](370_sibling_pre.md) · [Nearest studies](371_repair_prior.md). The 1B pilot in 368 shows a large effect of matching context type and little absolute gain in the best matched cell. 7B 368 and all 369–370 status counts are unknown. Model generation on 369 and 370 is in progress. Development data have been analyzed in related pilots.

## Deployment

Keep the same trained first-call OLMo 2 Instruct model from 363. Write SQL for a natural-language request on a given database using typed schema D, with a separate condition adding three retrieved examples M. The agent sees the submitted program's execution report. It can run one more language-model call. Switching to a second LoRA adapter on the same base model is allowed. The second procedure sees the question, schema, parsed first query if present and a deterministic report of an error class or result shape. This second procedure sees no demonstrations, no old answer, no evaluator signal, no row contents and no correctness indicator. It should output a complete answer and may repeat the first query. Keep the review instruction of 352. The final submission is determined by a harness specified independently. Score execution even if the second SQL was not selected. Single-call scores, ignoring the first, trusting the first when valid, and using a learned gate will separate a better model from a better final decision.

## Second-call training

From the same 2,271 original approvals train a separate rank-eight adapter for the second call. Always use the same approved target regardless of the correctness of a draft, the same training seed 3631, 144 updates of 16 examples, identical order, objective and optimizer schedule as the direct solver, 160-token limit when generating. Train on the direct D first attempts in each condition. Only the origin of the exercise changes.

- **Blank** sees the same schema and question with no attempt, status or repair directive, and the same requested output form. This is an independently prompted second proposal trained on the same questions. 
- **Original** receives a direct attempt by the untrained first solver generated during 369.
- **Current** receives the attempt by the full D-trained solver, which has studied the question.
- **Seen** receives an attempt from a 370 model trained on the database and question.
- **Held** receives it from an equally trained 370 model that did not see any question from the target database in fine-tuning.

For all these adapters, deploy after both D and M first calls from exactly the same current solver. Blank can be run once and evaluated in either pair with the appropriate cost. Compare also to using that solver for another call G, or M after D, or D after M, without a new adapter. Run a direct review by the current model and by the original model without extra review training. Record action status counts and language-model costs including exercise generation. No future judgments are allowed to enter the fitting.

## Target effects

Primary manipulation check is the change in the number of mistakes on 2,271 tasks between **Held** and **Seen**. Primary outcome is Held minus Seen in second-attempt execution success on the D-first tasks, counting invalid attempts as failures. Report both replacing a correct answer by a wrong one and correcting an earlier mistake. Changing a statement without changing success is a separate category. Report the same two comparisons after the M first call. Isolate the change attributable to the first call's use of demonstration retrieval. Compare the gains of learning on Held, Seen and Current to the cost-matched extra proposal. As a check of the value of harness decisions fit the two-call set selector and fixed rules from 364, using only the log of 1,436 calibration tasks. Preserve decisions before collecting grades. Use the same paired 10,000 bootstrap resamples of 28 development databases. A change in the error rate during exercise collection alone, or a gain that a simpler second call already achieves, is insufficient as method evidence. The task list is exploratory and results will remain development comparisons.
