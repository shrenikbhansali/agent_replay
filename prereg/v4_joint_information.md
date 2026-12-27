# Would separate evaluations already imply the six-response result?

27 December 2026. A retrospective identification check on [known outcomes](v4_overrides.md). The existing positive counts and the fact that there are no reverse events are known. We ask how much of this result an evaluator could infer without preserving the association between calls, under successively more informative records. This is a check on what the evidence adds. It is not another replication.

## Grade records

Use the same two contrasts and both lineups on BIRD and LiveCodeBench development, and the original pair on TabMWP development. Use complete paired fits. Work only on conflicts. Form six bits, three for each writer. The bits mean success alone, success with the passing proposal in the slot that training favored, and success in the other order. Set $P$ to the count with both triples equal to 110 and $R$ to the count with both triples 101. Report observed counts, bounds on $P$ and on $P-R$, and whether the sign is determined at the lower endpoint. Divide rates by the full bank when reporting task effects.

Preserve the seed index and which solver was the unique passer in every comparison. Consider these logs.

1. Six separate accuracy counts.
2. Each writer's full joint three-response histogram. This includes order sensitivity, unaided accuracy, and all joint conditional changes for that writer. What is lost is which question for one writer went with which question for the other.
3. In addition retain the count of conflicts solved unaided by both. Use all constraints together.
4. In addition retain all fifteen pairwise joint distributions across the six calls. This is stronger than an ordinary evaluation and can preserve substantial agreement information. Test whether it suffices to force a positive net count.
5. Separately retain each writer's full distribution of the two assisted outcomes **within the subset solved unaided by both**. This is a different design with extra conditioning. Also rerun log 2 within each database, contest, or table group to establish how far fine stratification gets without the exceptional diagnostic in log 4.

Here the possible populations are all nonnegative integer histograms over the 64 six-bit patterns with the specified exact margins. Bounds are finite-bank possibilities and need no statistical sampling model. The possible assignments need not be produced by available checkpoints. Use closed forms where available and integer optimization otherwise. Check constructive witnesses against every retained statistic and original group size, and compare small examples against brute force. For the model retaining only two histograms, let $p_h,r_h$ be each writer's counts of 110 and 101 out of $n$. The lower bound for P is $\max(0,p_F+p_L-n)$ and the upper bound is $\min(p_F,p_L)$. The sharp lower bound for $P-R$ is $\max(-\min(r_F,r_L),p_F+p_L-n)$ and the upper bound is $\min(\min(p_F,p_L),n-r_F-r_L)$. Pair as many negative cases as possible before minimizing the positive overlap, or the opposite for the maximum.

## Interpretation

If even two full separate evaluations can be consistent with zero crossovers, show one alternative pairing with exactly the same outcomes per writer and no joint events, when feasible. If the lower bound is already positive with weaker records, say how much is forced and avoid describing the effect as invisible. Identify the first nested record that certifies a positive sign on each dataset. A stronger log may still leave the size imprecise. These are missing *associations* among observed scores, different from a hypothetical lack of data on performance in particular orders.
