# Can credit on SQL examples change a Python writer's choices?

27 December 2026. Exploratory mechanism test after the [six-response comparison](v4_overrides.md), before calculating writer weight similarities or reading any output from edited models. This reuses two development sets. It cannot confirm how frequent the behavior is in deployed pipelines.

The original intervention changes the association between a response and the order of two acceptable solutions in an entire training run. The resulting parameter change includes the effects of all subsequent updates. Does that change depend on the particular problem or can it transfer to another task? The same mechanism should predict which token a writer is drawn to when two displayed solutions start to differ. This test uses no explicit choice digit.

## Intervention and controls

Use the archived [locked writers](../results/v4/crossover_lock.json) for each of OLMo 3 7B and Qwen3-8B. Do not combine weights across architectures. For each of SQL and Python take the three paired First and Last fits. For each such pair define $D=(W_F-W_L)/2$ in the effective parameters. With a LoRA update these are scaled products $BA$, so subtract the two products, never the individual low-rank factors. Add no extra gradient steps. Hold the coefficient fixed.

Use a writer trained under Equal on the **recipient** domain. For recipient seed indices 1, 2, 3 respectively use donor seed indices 2, 3, 1. Use a single common model initialization as the backbone. Each unedited writer carries its own adapter. Evaluate these nine settings under identical tokenized prompts and batches.

1. Equal alone, plus the recipient's original First and Last writers as positive references.
2. Equal plus or minus D from a different training run on the same dataset.
3. Equal plus or minus D from a different task, SQL to Python and Python to SQL. **Primary.**
4. Equal plus or minus the same cross-task change with fixed independent random signs on the input coordinates of each projection, shared by both donor adapters. This right-orthogonal transformation preserves every matrix's Frobenius norm and singular values while scrambling its input direction. It is a specificity control. It cannot rule out every kind of damage from model merging.

Record original adapter config and file digests, active scales, all input hashes and a small linear-layer implementation check. The causal claim is about the change in behavior under this intervention. A successful edit would be evidence of transfer in parameter space. A null is consistent with incompatible representations, weak effects and nonlinear models.

## First differing token

Use all 934 BIRD development questions and 221 LiveCodeBench development problems, never the chronological target. Use both original and replacement pairs with the same partner as the [original study](v4_writers.md). Keep the exact generation prompt for each order. Tokenize the two proposals as candidate responses in the training format, including Python fences or the SQL text and an end token. Require both prompts to be exact prefixes and both sets of response tokens to be identical across displays. Use the longest common token prefix as a supplied prefix. Exclude absent or identical proposals and ambiguous token boundaries, with counts. Use a maximum context of 8,192 and no truncation. No filtering on a model output or score. Report the fraction with at least eight tokens still to go in each continuation after the first disagreement.

Consider two proposals X and Y. Present both orders, always supplying the same common prefix. Let $p_1$ be the probability assigned to X's next token over the two different tokens when X is displayed first, and $p_2$ the probability assigned to Y's when Y is first. Compute $B=(p_1+p_2)/2$. This cancels an order-independent preference for one token. Measure $100(B_+-B_-)$, positive toward slot one. Also report the analogous difference of log odds, unconditional probability mass on either token, and greedy selection of each of the two versus a third token. These responses are conditional probes. No claim about ordinary greedy solutions follows from the two-token probabilities.

- Primary panel uses the original lineup and every eligible pair. Report paired means, differences from the scrambled control and both same-task references. Repeat on the changed lineup, conflicts, and long remaining suffixes. Show effects of reversing a sign, including differences in the likelihood of the passing solution by order on conflicts.
- Paired inference by 10,000 resamples of database or contest and independently of the three paired fit indices. Use 98.75% two-sided intervals across the four model-by-task comparisons, plus 95% descriptive intervals and every seed. Keep both orders and all edited outputs together. When stratum support disappears in a draw, omit that draw and report how many. A single seed measures variation across items only. Label the direction transferable across both tasks and both families only if all four primary intervals and the intervals for differences from scrambling are positive, with positive mean in every fit. A score contrast that ignores the mass on alternative tokens is insufficient to assert that the edit changes unconstrained generation.
- Report a separate descriptive similarity check. Compute Frobenius inner products of the effective deltas via the low-rank factors. Contrast across training seeds and tasks, controlling for identity of initialization. Adapter coordinates alone can rotate, and near-orthogonality can arise from initialization. No interpretation of the cosine alone as a causal result.

## When to move further

If cross-task changes alter first-token decisions, prerecord an unconstrained generation test using both edited recipients. Keep an unaided check and ask if any transfer survives at the level of exact text and grades. If the positive same-domain edit fails, separate that failure from the cross-domain question. A separate control can vary the task matter in a common prompt while keeping the representation of the proposals fixed.

Weight arithmetic and removal of behavioral bias have prior art. See [editing with task vectors](https://arxiv.org/abs/2212.04089), [Bias Vector](https://aclanthology.org/2025.coling-main.190/) and [Ethos](https://arxiv.org/abs/2403.08994). The new question concerns a contrast that preserves correct training responses as multisets within each microbatch and changes only their assignment, and its transport across tasks without a selection head.
