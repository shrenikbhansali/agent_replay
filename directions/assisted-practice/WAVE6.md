# Which answer becomes the demonstration when two answers pass?

24 December 2026 UTC · [New working paper](../../paper/selection/selection.pdf) · [Rebuild instructions](../../paper/selection/README.md) · [Priorities before reading the two-proposal results](WAVE5.md) · [Earlier advice paper](../../paper/assistance/assistance.pdf)

## Why lead with tie-breaking

Two collectors choose the first or the last solution that passes a verifier. Both retain the same answer whenever only one works. On a correct tie they can retain different answers. If we include each display order equally often, both collectors keep exactly the same successful targets for each training question in each gradient step. Nevertheless the choice changes whether the student will use a **unique** success on a new question. This produces a direct link from data collection to the future agent's choice. There is no need to posit bad advice in training ties, a spurious source name or a difference in which solver has more correct programs.

The [first four SQL comparisons](../../notes/1219_pair.md) all show it. OLMo and Qwen students trained on Spider reverse which order they prefer on both Spider and BIRD. In 157 of 457 BIRD conflicts, OLMo solves the question in just one order after each training procedure and switches successful order exactly as predicted. Zero switch the other way at this seed. These questions have identical accuracy averaged over orders and identical absolute sensitivity to the swap. The direction is missing from both summaries. On the whole BIRD split a fixed display order changes which training policy wins by as much as 12.91 points. Deployments can implement both fixed orderings without answer keys. The conflict-specific advantage is a separate analysis that uses the outcome labels.

The [arbitrary-source example](../../notes/1217_spider.md) is the algebraically cleaner controlled experiment. It matches every pair of variables as well. It remains important because the effect extends from a single training suggestion to arbitration between two. The [first two action benchmarks](../../notes/1216_first.md) show very little effect of a memory label. A distinct [unlabeled pairing test](../../notes/1214_first.md) changes which advice the agent takes, with smaller consequences for wins. [Changing a worked solution's form](../../notes/1215_first.md) increases OLMo's susceptibility to artificial numerical errors and has little effect with actual solver advice. These results rule out an expansive account of learned deference across settings.

## What could strengthen or overturn this direction

| Question | Test | Consequence |
|---|---|---|
| Does the effect depend on a lucky training seed? | [1219](../../notes/1219_pre.md) and [1217](../../notes/1217_pre.md) on both SQL sets, paired seeds and controls | Three seeds with positive lower bounds are required by each main test. Retain the full grid. |
| Does it survive a change of task or solution type? | [1220](../../notes/1220_pre.md) trains on verified worked solutions on GSM8K and evaluates both math sets and both SQL conflict sets. | A change in the student's final numbers when all training final values are fixed by input would strengthen the interpretation. SVAMP has only 42 natural conflicts. |
| Is the result peculiar to students reading their own answers? | [1223](../../notes/1223_pre.md) and [1227](../../notes/1227_verify.md) on Gemma 4 12B and Mistral Small 24B, as students on all four tasks | Separate pretrained families and sizes. No effect on unrelated students narrows the title and abstract. |
| Does the assignment reach ordinary knowledge questions? | [1224](../../notes/1224_pre.md) and [1225](../../notes/1225_pre.md) on ARC-Challenge, CommonsenseQA and MMLU-Pro | Use both digit and letter formats with independently generated proposals. Report the full evaluation, format failures and conflicts. A digit-only effect would be a template boundary. |
| Can matched global records still produce a preference? | [1218](../../notes/1218_pre.md) changes the chronology of exactly the same demonstrations | A positive result connects model updates with the changing harness and replay. It would rule out an explanation in terms of final archive counts alone. |
| Can we prevent practical harm? | Equal weighting of tied winners in [1219](../../notes/1219_pre.md) and [1220](../../notes/1220_pre.md) | Evaluate the weaker fixed ordering and the average on whole tasks, with original models and simply using the better proposal. A lower dependence without better outcomes is insufficient to claim an accuracy gain. |

[1221](../../notes/1221_pre.md) and [1222](../../notes/1222_pre.md) separately test explanations for the size and location of the label effect. The parallel [live agent evaluation](../../notes/1202_design.md) and [program practice comparison](../../notes/1209_pre.md) retain their own hypotheses. Multiple experiments reuse the same public populations and solvers. We will not count these as independent replications.

## What the current draft claims

The paper states a causal comparison within these interventions. It does not diagnose the internal model algorithm or claim a new state of the art. All first-seed estimates are descriptive. An ACL submission should lead with one phenomenon and one memorable intervention. Keep a result in the main story only if it identifies a cause, quantifies practical consequences, tests an alternative explanation or changes the scope. Preserve the earlier directions and adverse results independently of that editorial choice.
