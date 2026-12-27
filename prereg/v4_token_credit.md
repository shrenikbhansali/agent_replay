# When is a single token of credit enough?

27 December 2026. A new prospective training experiment on previously used benchmarks. Existing full-credit histories can switch a writer's wrong answers. No outcomes of the following loss intervention are known. Tests include two SQL datasets and a new task pair with different execution rules.

## Controlled question

Is the model learning from the first decision between two accepted solutions, or from the thousands of later tokens it can learn to copy? Repeat both entire answers in **every** fit. Use the same teacher-forced input IDs, in the same order, including response prefixes, and exactly the same weighted target token multiset inside each microbatch. Change which response gets loss weight at just the first differing token on tied displays.

Let $x,y$ be different passing answers in the exact response encoding, including an end token. Their longest common prefix $u$ is followed by two different tokens $a,b$. For prompts $P=xy$ and $Q=yx$ showing the two orders, the four rows are $(P,x),(Q,x),(P,y),(Q,y)$. Let F favor the first displayed proposal and L the last. Every loss weight starts at one. On designated token positions change the weight to two if the target occupies the favored slot, zero if not. The same response token in the other display always gets the complementary weight. For single winners use the same four rows with the passing target repeated and all weights one. Never train on two failures. The index $j=|u|+1$ is a position in the response.

| Contrast | Designated positions on ties | Question |
|---|---|---|
| Fork F, L | $j$ alone | Can learning at the first disagreement control a full generation? |
| Tail F, L | strictly after $j$ | Does the effect survive removing the direct preference at the first disagreement? |
| All F, L | $j$ and every later token | How large is the entire effect under this training recipe? |
| Symmetric | none | What accuracy and order sensitivity remain with equal weight? |
| Next F, L | $j+1$ if present in both responses | Does a neighboring single token suffice? |

Use the token sum divided by the total number of response tokens in each optimizer update. Each pair of rows in a microbatch has the same answer, its total weight on every response token is exactly two, and both displays appear. All positions preceding $j$ have equal loss at common weights for the duplicate target prefixes within each display. Subject to no active dropout, All therefore gives the same loss and gradient as F or L assigning only one answer per display with doubled weight. Use separate new fits for this control. Do not mix the historical optimizer into this test.

For $z_t(S)$ the model's pre-softmax score for token $t$ after context $S$, the contribution to the F-minus-L loss numerator under Fork is exactly
\[
 -2\left((z_a-z_b)(Pu) - (z_a-z_b)(Qu)\right).
\]
The log normalizers cancel. At any fixed parameters the All loss difference is the sum of the Fork and Tail differences. This equality also holds for their gradients at a common point. It need not hold after separate optimization. We predict an unusually large behavioral effect from Fork because the prefixes are still identical when this competition occurs. Past that point the observed response already helps identify the intended continuation. If Tail alone reproduces the preference this is important contrary evidence.

## Training and evaluation

- Use the same task-specific original proposal banks as the [displayed name study](v4_name_credit.md), without labels. BIRD uses 520 examples per seed sampled from the matched training split. Python uses 216 LiveCodeBench training examples. A dropped final item on SQL is determined by the shared seed before treatment. The evaluation here does not include the earlier chronological Python target.
- Qwen3-8B and OLMo 3 7B. Seeds 142701, 142702, 142703. Rank 16 LoRA with scale 2 on all attention and MLP projections, zero dropout. One epoch, AdamW without weight decay, learning rate 0.0001 with 5% linear warmup then cosine decay to 10%, clip at 1. Batch of eight full sequences in microbatches of two. Retain all four sequences or stop. Verify every weight restriction, input and target digest, initialization and step count. Report the token proportion eligible for changed weight in each arm. Four rows on each tie have one weight changed under Fork. The token fraction counts all four over all response tokens, including single winners. This is not a claim about the fraction of model gradients, compute or bits of information.
- Evaluate on all verified single-winner conflicts for OLMo 3 7B and Qwen3-8B on public BIRD (460) and Spider (305), and OLMo 3 7B against Phi-4 on APPS with the exact enrollment in the name study. Use the same solo and two anonymous prompts and same independent execution checks. These are conditional diagnostics. Do not infer total task accuracy. Every fit is run on every conflict. Report cap and invalid response counts, solo accuracy, accuracy averaged over both orders, and the two deterministic order accuracies. No list of possible answers constrains the decoder.
- First run both Fork histories and both All histories for each reader. Then Tail and Symmetric, three-seed replications and the neighboring token control as capacity permits. Report missing or failed cells and never count individual panels as independent replications when they share the same reader. Use publication decisions only on complete paired comparisons.

## Readout and falsification

For each writer, measure the accuracy gap (passing proposal first minus passing proposal last) on all conflicts. For each intervention $h$ compute $C_h$ as half of the difference between the two gaps under F and L. Also count the six responses with both unaided writers correct and both following their respective rules in both displays. Report the reverse conjunction and exact failure copies. Use all conflicts for the denominator. Report the corresponding conditional fraction among joint solo successes separately. Report $C_{\rm All}-C_{\rm Fork}-C_{\rm Tail}$ to check whether update dynamics departed from additivity.

Primary estimates are $C_{\rm Fork}$, $C_{\rm All}$ and $C_{\rm Fork}-C_{\rm All}/2$. Use 10,000 paired resamples over database or APPS problem and independently over paired seed, 95% and 99.167% two-sided intervals (six panels for each specified comparison) and each seed. Treat an incomplete first seed as exploratory. Call Fork sufficient for most of the observed position effect on a panel only if the lower adjusted bounds of all three contrasts exceed zero, all paired seeds have positive effects and the changed weight fraction is below 5%. Avoid reporting a fraction recovered when the denominator is uncertain. Require an advantage over Next for a claim about the particular token and report Tail even if it does better. Reserve a general claim for both reader families across domains. Strong results on only one benchmark narrow the claim. A positive score for the separate [weight intervention](v4_weight_transfer.md) is neither necessary nor sufficient for the result here.
