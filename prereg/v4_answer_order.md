# Does coupling matter on ordinary multiple-choice benchmarks?

**28 December 2026, 15:12 UTC.** Prospective extension after the [PPE coin result](v4_single_switch.md), [scope study](v4_coin_generalization.md), and [audit](v4_file_audit.md). Several of these datasets were used in earlier, unrelated studies, including an older OLMo 1B/7B permutation grid. We know the file sizes, numbers of alternatives and a few earlier flag counts. We have not consulted permutation scores for the following contemporary models in this experiment. This is a new controlled evaluation on public data, not previously untouched test data or evidence of pretraining generalization.

## Scientific contrast

Order sensitivity and worse results on deliberately difficult permutations are known. The question here is whether the probability of finishing first depends on how **uniform** permutations are coordinated across questions. Every model gets the same presentation. A fixed global shuffle is score blind. The one-coin rule uses a single model's scores. It is a stress test. It does not imply that a standard evaluator chooses orders to benefit a model.

Compare two legal supports on exactly the same questions.

1. All $K!$ permutations of option indices per question.
2. Only permutations that leave the keyed answer in the position it occupies in the original file. Thus only distractors change position. This uses the key to define the legal set. The first support is primary.

The first setup does not require a reference to a key to sample a file, except when deliberately using a correctness statistic. The second isolates changes while holding the correct letter fixed. Duplicate strings count as separate slots. Each score is a correctness indicator on one question.

## Panels fixed in advance

* Complete [ARC-Challenge test](../env/qa_arc.json), 1,172 questions, and [OpenBookQA main test](../env/qa_openbook.json), 500 questions. These are the first deployment tests.
* [CommonsenseQA validation](../env/qa_csqa.json), all 1,221 publicly labeled examples with five choices. This checks a much larger permutation set.
* [MMLU test](../env/qa_mmlu.json), 25 examples in each of the 57 subjects, 1,425 questions. Within subject take the 25 smallest SHA-256 values of the ASCII string `v4-20261228/` followed by the zero-based original file row number in decimal. If resources allow, extend to all 14,042 using the same rules without replacing this balanced panel. Decide by throughput and queue availability, not effect size. Keep the two denominators explicit.

Primary models, in order, are the existing six judges, now answering questions directly. They are OLMo 3 7B, Qwen3 8B, Qwen3 14B, Mistral Small 24B, Granite 3.3 8B and OLMo 3.1 32B. Repeat with all ten after adding Qwen2.5 7B and 14B, Phi-4 14B and Gemma 4 12B, in that order. Do not pool the panels or promote a retrospectively chosen subset. Report the paired Qwen3 and paired OLMo gaps at both scales as secondary checks if informative. Use local pinned weight snapshots, native chat templates and one user message. Disable thinking on models with a template switch. No tools, examples, additional corpus, or demonstrations. No in-context key, subject, permutation ID or model name.

## Measurement

Render exactly `Answer with only the letter of the correct option.`, a newline, the stripped question, a newline, then one option per line, e.g. `A. ` followed by its stripped text. Assign A through E as needed in the **displayed** order. Verify the next-token continuation at the actual template boundary. Use highest next-token logit among the displayed letters, with ties to the earliest letter. Separately report ties, how often the best vocabulary token is a displayed letter and total probability of the letters. This measures a forced-choice protocol. Do not call it free-text accuracy. Never truncate. Use bfloat16 weights and ordinary native last-token logits. Check a random subset without batch padding, including greedy changes. Hash the inputs, output lengths and checkpoints and re-read the saved chunks before analysis. Recompute answers from the mapped positions of original keys. Keep raw text, keys, prompts, tokens and model outputs local.

Use all questions for the mechanical score. For an interpretation relying on the meaning of the question, repeat after filtering likely positional references in questions or answers, repeated alternative text, and all ties for maximum letter logit under any ordering by any model in the relevant roster. Freeze the exact filters before running. Report how many are affected. A string filter is imperfect. A secondary order-invariance analysis may condition on unflagged questions only so that the score-dependent tie filter does not select questions.

## Primary outcomes per panel and support

Give all models' native-order and exact permutation-mean accuracies. Rank by **expectation under the support**. Select the top two, resolving exact ties by the listed order for reporting, and flag any tie. This defines the target and its main rival without looking for a favorable rule. Report at least the following for each panel and support.

* **Independent draws.** Give the exact overtake probability of the second model against the first, a union upper bound on any strict overtake, and a lower bound on retaining strict first. Ties are separate. Test the earlier within-panel 5% familywise total-score bands and show the actual scores relative to the bands. These are conditional diagnostics, not assumptions about how source orders were made.
* **Global shared index.** Use one shared uniform location to take the same quantile of each row's lexicographic list. This is exactly one permutation shared across all questions for fixed K with the full support. With the second support, index permutations of the distractor list in native order and restore the correct slot. Each row remains uniform. Give exact frequencies of strict winners under these draws.
* **One shared coin.** Apply the [two-thirds rule](v4_single_switch.md) using only the second model's correctness on each displayed option ordering, including uniform splitting of ties. Check every pairwise tail by integer convolution conditional on the branch, and bound strict first by the maximum and union of rival loss events. Report numerical bounds, including negative or inconclusive ones. No search for a branch probability. Report margins of at least 1 pp in addition to the strict criterion.
* **Score information.** Apply the same coin to the top-letter logit minus the second largest in that question, ties split uniformly. This statistic needs one model's forecasts but no key. This describes the ranking of options for the draw, not the process of designating a target or (in the limited support) a correct slot. Keep all results. Use a stronger comparison using the second-minus-first credit difference for diagnosis.
* **Possible majorities.** Test every model separately by the median bounds. Seek checked feasible files where a majority remains possible. Count unclassified models separately. For the second-highest mean extend to a sharp upper probability if supported by a matching certificate. Do not infer attainment from a pair bound.

The clearest generalization would be a strict majority by the direct one-model rule on another standard task, with substantially smaller chances of an overtake under independence. Report the full matrix whichever way it falls, distinguishing file-dependent comparisons with small expected gaps from stable leaders. Check whether the result survives the stricter support, filters and larger roster. The need for a score-informed draw, transfer across actual programs and the possibility of detecting the draws remain separate questions.

## Computation

Enrollment and grading use CPU jobs. Run the two smaller benchmarks and balanced MMLU first, with a separate CommonsenseQA wave. Estimate costs of full MMLU from throughput on the smaller questions and the local token counts. Use single-device inference on ICE H100 or H200 with length-sorted batches, fixed chunk boundaries and resumable artifacts. Keep partial coverage separate if any model proves unusable. No newly generated labels or results can change prompts, filters or the roster.
