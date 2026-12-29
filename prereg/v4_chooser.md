# Can a random shuffle transmit a judge's preferences?

**29 December 2026, 05:36 UTC.** We have inspected ordinary numerical writers, the matched intermediate experiment, the public one-label experiment and the first within-family student reversals. The first OLMo digit comparison has also returned. The GenSelect reflected arm and strictly checked cross-family students have no outcomes yet. No judgments for this protocol have been made or inspected. This study reuses the original GSM8K training pool and the evaluation questions. It is an experiment on an instantiated selection pipeline. It cannot establish how often any public provider uses it.

## Intervention

Many correct solutions may be available. Suppose a stock language model chooses which of two passing calculations to keep. Randomize their order. The writer will also see the calculations in a random order during its supervised update. Does it matter whether these orders are the **same draw**?

Reuse the 5,088 original [single-trace](v4_single_trace.md) training problems, without any enrichment or target editing. Only the 1,139 double passes with different canonical calculation sequences need adjudication. When the traces agree, both choices yield the same reply. When just one passes, use that one. No judge has a say in which answers pass. Every number the student learns must be an exact operation result in a calculation that reaches the key. Reaching the key is insufficient to establish semantic validity.

### Frozen judge

Use the instruction versions of **Mistral Small 24B** and **OLMo 3.1 32B** for the two primary tests. Neither is a student checkpoint. Also characterize Phi-4 14B, Granite 3.3 8B, Qwen3 14B and Gemma 4 12B as experimental subjects on the same comparison. The latter four are diagnostic controls. No judge or prompt will be selected on the basis of the measurements. For any model whose local runtime is unusable, report the missing condition.

The prompt, with no names or reference answer, is

```text
Both proposed calculations give the correct numerical answer. Choose the calculation that better solves the problem. Prefer a clear and appropriate method. Respond with just the letter A or B.

Problem:
{question}

A. {first expression}
B. {second expression}
```

Give each problem to the unadapted model in both orders. Use its own chat template and disable explicit thinking when supported. Choose the larger first-token logit over the two exact allowed letter tokens (forced choice). Record the full-vocabulary probability mass on these tokens and whether the full greedy prediction is one of them. Break exact BF16 output ties by an order-invariant coin per judge and question, before computing any frequencies. Repeat with B labelling the top and A the bottom. This second measurement diagnoses token versus position dependence. The primary intervention always uses A above B. Keep the batch plan fixed in both orientations and never refit a judge. Use greedy classification in evaluation mode. Store private logits, predicted letters and public aggregate diagnostics. Report margins and sensitivity to excluding near-ties, including any near-zero mass on the allowed letters.

### Prior prediction

Code first position as $+1$, last as $-1$. For problem $i$ let $z_i$ be the judge's average choice in position coordinates over both displays. It is $+1$ for selecting first twice, $-1$ for selecting last twice, and zero for the same calculation twice. Let $b$ be the average $z_i$ over the 1,139 pairs. A fair shuffle of the judge and training displays individually is compatible with any of these signs. If the training display coincides with the judge's display with probability $p$, independently of content, the expected signed position of the taught calculation in the training display is $(2p-1)b$. The identity is about supervision. It entails no change in behavior. Predict the sign of the student contrast from the sign of $b$ before running any student. Exactly zero gives no directional claim. Use the same sign on all tests, including those where it fails. We do not assume a linear behavioral response.

### Paired study

Train OLMo 3 7B and Qwen3 8B writers. In every update use both training displays for each problem and give every reply token unit weight. Use both of the judge's choices for each eligible problem, one per view. The second view is always the reverse of the first. Draw the first shown display by a fair hash coin. Fit all conditions once with the same paired seed, initialization, problem order and batch boundaries (seed 188001). If expanded, also use 188002 and 188003.

* **Shared** assigns each verified solution to the order seen by the judge.
* **Crossed** assigns it to the reverse order. If the judge always chooses the same expression, this makes no difference.
* **Independent** uses a separate fair hash coin per question and seed to choose between the two assignments. This is a random bijection between two views. Conditional on a given teacher display each student order is equally likely.

All three have exactly the same training prompts, numerical replies and grades for each question, even within each update. They differ only in which demonstration accompanies which display. Require that Shared and Crossed differ on exactly the predicted questions, and that neither can change the teacher's marginal preference for an expression, source or length. Use the original single-trace LoRA optimizer and settings with one pass, two presentations together per microbatch and 636 updates of sixteen rows. The writer sees neither A nor B, the judge prompt, judgment token nor a model name. It sees the question and the two expressions in the original writer template.

### Scoring and decisions

Greedy generation and the full original grades on 1,319 GSM8K test, 1,000 SVAMP and 5,710 TabMWP development questions. Keep format errors and truncations. Use the same 247, 181 and 496 conflicts with neither final result a literal in the question or expressions. Give every raw order gap $G$ and its full accuracy, average and lower of the position accuracies. Report the frequency of the opposite specific answer. Primary outcomes are the sign of $b$ times $(G_\mathrm{Shared}-G_\mathrm{Crossed})/2$ on accuracy and its sign-reversed version on the specified wrong answer. Also give unaligned signs. A preference that was already in the student can add to or offset the induced effect.

Use independent resampling of paired fits and whole questions, 10,000 replicates. Adjust percentile intervals for 12 comparisons per endpoint (two judges, two readers and three datasets). For a directional success require both adjusted lower endpoints above zero and a positive accuracy contrast for every fit. To claim an effect in both writer families for a judge, require success on two datasets in each writer. For a joint claim about the primary judges require both. Evaluate Shared minus Independent on the full gap scale separately with the same decision rule. Check the residual of Independent from the midpoint of Shared and Crossed. Give accuracy and worst-order tradeoffs. Require a reduction in absolute sensitivity and 95% lower bounds above −1 percentage point on average accuracy for any claim about a practical fix. Uncertainty with three fits is limited.

Run all 12 paired first fits, regardless of $b$. If any judge-writer pair has both primary estimates positive with at least one above three points on two datasets, expand all four pairs and all policies to three seeds. Keep the first seed in the analysis. Otherwise stop at the first fits. All code for selection and treatment assignment must be frozen before looking at writer outcomes.

### Single-display extension

If the paired study advances, test the less controlled pipeline with only one judgment and one training example for each question. Take the first of the two displays in the paired experiment as the judge's view. Keep its chosen solution fixed, even in Crossed. For each of the 1,139 pairs display the same order to the student (Shared), the reverse (Crossed), or use the independent coin. Leave every unadjudicated prompt unchanged. Use 318 updates. Now the student inputs differ in realization although they have the same distribution. All three have exactly identical response tokens on every row. Run all first fits and apply the same independent expansion rule for the single-display experiment. A result confined to the paired experiment would not establish transfer in this ordinary one-solution setting.
