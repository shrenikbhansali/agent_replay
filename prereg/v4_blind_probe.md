# Can random inputs predict which answers gain from a preference update?

27 December 2026. Follow-up to [random activations of the SFT](v4_unnamed.md) and [feature counts on training ties](v4_hidden_external.md). Known in advance are the Zephyr external contrasts, the public Tülu orientation and the archive experiments. Qwen3 and OLMo 3 comparisons and the new HelpSteer experiment are pending. The Zephyr test is exploratory. No probe below has run.

## Question

Suppose we have access to the two models but cannot use the candidate questions or responses to query them. The output projection might be frozen, as in the adapter fits. Can we predict which fixed pairs change direction from a cheap unconditional token readout? Compare it with methods using the actual training labels, length and source exposure. We also ask how much of the assignment to an anonymous training file can be recovered without labeled training pairs for any other model.

## Identity, score and controls

Write $a_j(c)=\log p_A(j\mid c)-\log p_B(j\mid c)$. For any fixed context bank $U$ define $\mu_j=\mathbb E_{u\in U}a_j(u)$. The log-likelihood change on a continuation with tokens $y_i$ is exactly

$$
\sum_i\mu_{y_i}+\sum_i [a_{y_i}(q,y_{<i})-\mu_{y_i}].
$$

Only the first term can be evaluated on unseen answers from these context-free summaries. There is no reason for the second term to vanish. A choice of constant shift in $\mu$ affects answers of unequal length. Show the baseline with all tokens, the same score per token, and the result without a final EOS. Also report unnormalized logit change, change in log mean token probability and the dot product direction of the final SFT state where available. Keep sign and magnitude separate. Do not retune the score to test examples.

For each reader draw the same 64 sequences of length 32 of independent uniform **non-special** token IDs in ascending ID order, PCG64 seed 146332, sampling indices as int64. Use the entire tokenizer vocabulary intersected with valid model IDs. Prepend one BOS if defined. Pool after reading each of the 32 non-prefix tokens, weighting every context equally, including the last. Reuse the same sequences across checkpoints, no chat template. Score all returned vocabulary logits, including special tokens. Retain only the mean log-probability, mean logit and log of mean probability per token, plus deterministic checks. Include BOS-only or the first token of each sequence as a shorter sensitivity. Record the number of forward tokens and the actual compute time separately from answer encoding. The query budget excludes any labeled or natural-language example and includes all 2,048 contexts per policy plus prefixes. Do not silently include sanity checks or SFT calibration in claimed savings.

## Cohorts

* **Zephyr archive**. Use 12 adaptations, three seeds each Released vs Reversed and Random vs Soft, plus the shared SFT. Verify all hashes. Use the same unseen Arena and AlpacaEval task pairs as [the main transfer test](v4_hidden_external.md). Each paired policy contrast is computed using only its own parameters and these random probes. Compare to the frozen lexical predictor, source exposure, the longer rule, and zero, with no refitting. The controls can be large too. Assess rank direction on the continuous change and performance restricted to pairs that flip a decision. A prediction of which side wins a change is different from a forecast of whether the decision changes.
* **Qwen3-8B and OLMo 3 7B**. Test both in two interventions. On H4, Released vs Reversed, transfer to Arena and AlpacaEval. On the [orientation trial](v4_orientation_trial.md), Higher vs Min, transfer to HelpSteer validation, decisive HelpSteer2, Arena, and all filtered RewardBench pairs. Also include short vs coin and symmetric labels where available as secondary analyses. For each intervention use the three original paired seeds. Match the exact text encoding, completion cropping, EOS, and pair IDs used for the actual likelihood scores.
* For matched released files, aggregate the scores over signed counts on the two sides to compare with the model-file readout. Interpret the protocol as a black-box score with access to the *entire* output distribution. Distribution access is strong and much more than a handful of generated responses. No credentials or opaque inference services are involved.

## Primary evaluation

For model pair A and B, let $y$ be the sign of the winner of a fixed answer comparison by reference-relative full likelihood, with $+1$ for the first answer and zero on equality. Let $s$ be the difference of summed **mean log-probability changes** for the two answers. Measure $T=50\,\mathrm{mean}[\mathrm{sign}(s)(y_A-y_B)]$ percentage points. A correct directional prediction on a fully changed case contributes +100, a wrong one −100, a case with no decision change zero. Also report the conditional rate among switched decisions, the switched mass, Pearson correlation through the origin with the continuous paired change, cosine after removing the equal-length term, raw zero error, and mean absolute error in log-ratio units. Distinguish inputs with no cutoffs and length gaps at most 10% from the full set.

Use matched fits and prompts for resampling. Weight pairs equally within the prior H4 transfer comparisons, matching their estimands. For HelpSteer interventions weight prompts equally after averaging comparisons on a prompt. Report empirical intervals and directions for every seed. For the four new H4 cells and separately the four HelpSteer evaluation tasks per reader, claim uniform sign prediction only if all seed points exceed zero and all marginal 98.75% paired intervals exclude zero. Compare to the longer rule in exactly the same way before claiming incremental value. Include losses and nulls. Source-conditioned signs are a different, more informative comparator. Any calibrated forecast or new architecture is a further exploratory test.
