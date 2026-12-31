# Implementation details fixed before held-out utility access

The [secondary tests](rank2_identity_controls.md) retain the primary decisions in [protocol 1](rank2_identity_v1.md). MMLU-Pro Tülu scores are still being obtained. These choices see the same historical summaries disclosed in the secondary protocol. Neither new assessment outcomes nor LLMRouterBench historical numerical measures have been inspected.

## Decision audit

On each of 30 panels freeze H and P. Let w be the primary item weights and p_is the uniform raw tie mass. Compare P minus H independently on each finite table. Reserve exactly b=8,16,32,64 graded slots. Each repeat and each paid pair, including a null pair, counts at full cap. Compare the following unbiased designs at the same cap with independent draws and replacement.

* Item first. Draw i by w then s by p_i. Charge two grades, return Y_is − Y_iH.
* Disagreement. Restrict that distribution to s≠H, return ρ times the difference, with ρ the original probability of disagreement. Use H with zero cost if ρ=0.
* Pair control. Draw i by w and a uniform unordered pair of systems. Return zero unless H appears. For its partner s, return binom(T,2) p_is (Y_is − Y_iH). Also include a stronger fixed-H control choosing the partner uniformly with factor T−1. These controls are inefficient by construction and cannot establish superiority against item-first.
* Single-slot alternative. Let c_is=w_i (p_is−1[s=H]). Sample each grade proportional to |c_is|, return ρ sign(c_is)(2Y_is−1), so b single draws. The target is unchanged since the coefficients sum to zero.

All Y in [0,1]. Use seed 2026123163 and 8192 repetitions. Compare exact standard deviations in percentage points and simulated probabilities of choosing P by positive sample mean, ties to H. Report expected regret against the better of the two frozen policies and benefit/harm relative to H. As a conservative disagreement safeguard allow adoption only if the normalized sample mean minus sqrt(2 log(20)/n) is positive for n=b/2 pairs. A second conservative decision adopts only if the product mixture of (1+λD_i) over the unscaled differences, equally weighted over λ=.25,.5,.75,1, exceeds 20 at the chosen cap. These are separate one-sided 5% tests under independent conditional draws for each fixed panel and cap. Report each. No repeated-testing or adaptive stopping claim. At fixed b>0 a negative decision with a conservative rule is not proof P is worse. Also report the cost of reading the entire nonzero coefficient support, since on small panels a census can be cheaper than randomized auditing.

## Input validity and agreement

For MMLU-Pro use the last nonblank line of the exact retained suffix. Remove all literal asterisks, underscores and backticks from the line then require full case-insensitive regex match

~~~
\s*(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*)?[:=]?\s*)?[\(\[\{]?\s*([A-J])\s*[\)\]\}]?[.!。]?\s*
~~~

For agreement use counts over accepted letters, or sum historical acceptance probabilities by letter. Use uniform vote counts if all valid weights vanish. Tie uniformly first among maximizing letters, then among all valid supporters. Fallback to uniform over all systems if no letter is valid. For LiveCodeBench use each actual extracted code string without the synthetic outer fence. Tokenize with the Unicode expression `\w+|[^\w\s]`, case sensitive. Evaluate cosine similarity of frequency vectors including punctuation. Compute unweighted and historical-acceptance-weighted mean similarity to other valid responses excluding self and renormalizing. Choose a valid medoid by maximizing similarity, ties to uniform mass. With a single valid response choose that response. If all other response weights vanish use uniform other responses. Never execute code. For overlap sensitivity, name exclusions pertain to generators. In the two training-series controls, retain Skywork alone or Tülu alone and refit H, P, F and O on the same full roster. These controls test stability under roster changes, without assuming independence.
