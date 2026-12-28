# What if the first disagreement and the rest of the answer teach opposite rules?

28 December 2026, 03:35 UTC. The [original loss study](v4_token_credit.md) has first-seed Qwen and OLMo SQL scores for the full and first-difference arms. Python fits have started but we have no Python scores for this loss study. No conflicting assignment has been run. On two *observational* studies of public preference models the first disagreement gives inconsistent retrieval results. That evidence has a different estimand. Our question here is causal and concerns free generation after supervised training. The evaluation databases and tasks are reused. This is a registered extension, with no new claim of untouched data.

## Why this comparison

A preference between two sequences can be much easier to learn at some positions than others. At a common prefix both answers remain possible. After the paths separate, the teacher-forced answer prefix identifies the correct continuation within this pair. Giving one answer more weight changes the frequency of such prefixes. It need not change the conditional distribution at them.

For a finite set of distinct correct strings, include an end token and form a prefix tree. If two target laws $p$ and $q$ have the same support, the chain rule gives
\[
D_{\rm KL}(p\|q)=\sum_{u \,\mathrm{branching}}p(u)\,D_{\rm KL}(p(\cdot\mid u)\|q(\cdot\mid u)).
\]
Here $p(u)$ is probability of reaching a prefix, conditioned throughout on the displayed prompt. At a node with one child the local divergence is zero. The number of branching nodes is at most the number of leaves minus one. With two leaves just one next-token conditional changes. This elementary identity holds for the specified target distributions. A shared neural model, imperfect optimization and movements at off-support prefixes mean it **does not predict the trained effect by itself**. In particular, no finite KL claim applies to opposite deterministic labels. The loss intervention below separates changes in next-token targets from changes in which prefixes receive loss. We want to learn which determines behavior on new tasks.

There is related work on [token weighting](https://arxiv.org/abs/2306.00398), [medical preference supervision](https://arxiv.org/abs/2606.12590) and [competing branch and suffix effects in generative recommendation](https://arxiv.org/abs/2612.01649). We make no novelty claim for locating the first difference, the chain rule, or weighting a token. Our question concerns competing assignments among two accepted programs and later adherence to a failing proposal, while all token and display marginals are fixed.

## Factorial experiment

Use the [original enrollment](../results/v4/token/enrollment.json), exact inputs, optimizer, masks on single winners, seeds 142701–142703 and checked execution grades. Use two independent signs, $b$ for the first answer token that separates the two correct continuations and $s$ for every token strictly after it, including the end token. Plus gives double loss to the first displayed solution and zero to the second, minus reverses these weights, and the shared prefix keeps weight one. All conditions include all teacher-forced sequences. The amount of weighted supervision at every answer token in its two presentations is two. Check equality in every gradient accumulation. No outcome is used to choose the position.

| Assignment | First disagreement | Later tokens | Source |
| --- | --- | --- | --- |
| FF | First | First | Original All F |
| LL | Last | Last | Original All L |
| FL | First | Last | New |
| LF | Last | First | New |

Use Qwen3-8B and OLMo 3 7B as primary readers. For each arm and fit let $g$ be accuracy in percentage points with the correct proposal first minus with it last. For a diagonal comparison $C=(g_{FF}-g_{LL})/2$. For the competing histories $J=(g_{FL}-g_{LF})/2$. The two main effects measured the same way after averaging over the other sign are $(C+J)/2$ and $(C-J)/2$. Report the interaction $(g_{FF}+g_{LL}-g_{FL}-g_{LF})/4$ as well. Weight questions equally within a benchmark. Keep the six original reader × evaluation panels and their population definitions. Report the number of affected later tokens for every one affected first token. This ratio excludes all common-prefix tokens and all single-winner tokens.

**Directional test.** We predict $J>0$ where $C>0$. Require all three seed estimates positive and both 99.167% two-sided intervals above zero on a panel. These are the [original paired 10,000-draw intervals](v4_token_credit.md) that resample paired seeds and databases or coding problems. The stronger quantitative target additionally requires $J-C/2>0$ by the same rule. Report exact six-response events and their reverses, the rate of generating a correct solution alone, mean assisted accuracy and copy rates. Interpret a positive $J$ as domination of the *direction of the order effect*, leaving relative effects on overall accuracy open. A null or reversal limits the claim even if a single position by itself suffices. Show pilots separately until all three seeds per model are complete.

## Additional scale and model families

Test the same FF, LL, FL and LF contrast on Qwen3-14B, OLMo 3.1 32B Instruct and Mistral Small 24B Instruct 2501. Keep the live BIRD, Spider and APPS cohorts identical to the original writer experiment. Use the same prompt text with native chat templates, disabling optional Qwen thinking. Do not require identical tokenization between readers. Reduce evaluation batch sizes and token budgets as needed to fit the larger models. Keep the two-question optimizer step. Check zero dropout, tokenizer behavior, supervised token budgets and no truncation before fits. A non-supported model, failed run or partial set will be disclosed. The first seed on every extension is a scale check. Replicate with the other two seeds where capacity permits, keeping all attempted results. First-difference-only arms for these models provide a secondary test of sufficiency.

## Interpretation and release

The hard-negative target at evaluation **never** receives positive weight for that error during training. Both target options involved in a training contrast passed the training grader. We do not know if all accepted programs are semantically correct. Distinguish exact copies and programs that independently fail. This is a strong, artificial stress test of which signal wins. It does not estimate how often such assignments arise naturally. Publish masks, aggregate counts, model configuration and scripts. Keep model files, generated answers and per-question identifiers local.
