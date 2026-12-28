# When can a majority win under fixed row laws?

**28 December 2026, 15:21 UTC.** Theory note for the [answers](v4_answer_order.md) and [reward-model](v4_single_switch.md) panels. This comes after seeing all earlier PPE probabilities and before grading the new multiple-choice runs. There are two questions. Do the sharp finite constructions reflect a more general limit? When can an evaluator do nearly as well with one model's score column? The mathematics here is a proposal for checking. The elementary upper bound is related to known results on extremal dependence and quantile aggregation. The new application concerns a single joint event defined by all rivals.

## Upper and lower bounds for first place

Fix rows $i=1,\ldots,n$, options with probabilities $\pi_{io}$, and a target. Let $d_{ioj}$ be its credit minus rival $j$'s credit. All models see one file. In this note a strict first place means every total is at least one integer credit unit above the rival. For $p>0$, define

$$
H(p)=\max_w\min_j \frac{1}{p}\sum_{io} w_{io}d_{ioj},\qquad
0\le w_{io}\le\pi_{io},\quad\sum_o w_{io}=p\quad(\forall i).
$$

1. If any joint distribution with the specified row laws produces first place with probability at least $p$, then $H(p)\ge1$. Take weights equal to each joint probability of an option and the winning event, thinning wins randomly to probability p if necessary. Equivalently, for every convex combination of the rivals, the sum over rows of the upper-$p$ tail means of the resulting scalar surplus must reach 1. This follows by finite minimax. For each combination a row maximizes its contribution by filling its largest surpluses first. At $p=1/2$ this gives the earlier median test and a way to tighten it with several rivals.
2. Conversely, any feasible $w$ defines a **two-branch construction**. With probability p draw independently from $w_{io}/p$, and otherwise independently from the normalized remainders. A positive conditional mean does not guarantee victory on each draw. Nevertheless, writing $h_j$ for that conditional mean of the total gap and $R_{ij}$ for the within-row range of the gap on the high branch, a lower bound for the probability of strict first if all $h_j>0$ is
$$p\left(1-\sum_j\exp\left\{-2 h_j^2/\sum_i R_{ij}^2\right\}\right)_+.$$
Constant positive gaps contribute zero failure probability. This follows from bounded independent sums conditional on the high branch and a union bound. Use exact convolution in finite applications.
3. Consider $L$ copies of the entire finite score table. Each row of each copy has its original marginal, and dependence across copies is unrestricted. The largest probability of strict first converges to $\sup\{p>0:H(p)>0\}$, with the empty set taking value 0. For the upper bound, average the successful masses across copies. These feasible weights give at least $1/L$ against every rival. For the lower bound, reuse one high/low draw globally with any fixed feasible $p$ having $H(p)>0$ and use independent choices conditional on the branch, including across all copies. Exponential decay in L handles each rival. No strictness or nondegeneracy assumption is needed beyond the strict win event and a fixed finite roster. The case $p=1$ uses the unconditioned product. Copies are a mathematical sequence of scoring problems. They are not additional statistical evidence. A nonpositive limit for a particular lineup is possible.

## Why sort by one model's own grade?

Suppose every model has a binary grade per option. Fix the designated model, high-branch probability p and the class of assignments independent across rows conditional on a shared bit, with **uniform treatment of equally graded options within each row**. A row with target success probability $q_i$ can put at most $\min(q_i,p)$ success mass on the high branch. The target-only rule attains that on all rows at once.

For every rival, the gap lies in $\{0,1\}$ if the target is correct and $\{-1,0\}$ otherwise. Any draw within the first group simultaneously weakly improves all gaps over any draw within the second group. Couple Bernoulli events by a common uniform random number for each row and reuse within-class choices. The high-branch probability of achieving **any specified set of lower bounds on all the total gaps** is therefore simultaneously maximal under this restriction. This does not maximize the unconditional victory rate or cover general five-decision row scores.

In particular, for rival $j$, let $a_{ij}$ and $b_{ij}$ be the conditional mean gap given target failure and success. These satisfy $a_{ij}\le0\le b_{ij}$. With $q_i=0$ or 1 take the missing category value as zero. The change from the unconditional to the high-branch expected gap over all rows is
$$
\frac{1}{p}\sum_i(\min(q_i,p)-p q_i)(b_{ij}-a_{ij}).
$$
It is nonnegative, potentially zero even for a very order-sensitive target. The rival and target may move together. This quantity, instead of the target's own gain, might explain variation across multiple-choice panels.

## Plan for use

* Try to break the finite and limiting claims on small rational problems, including flat zero conditional margins, incompatible pairwise wins and missing grade strata. Verify actual conditional moments by a separate path.
* For multiple-choice panels compare the target's original expected deficit and the high-branch changes against each rival. For score tables with several decisions per row, measure when and why a grade ordering disagrees with an ordering by conditional gap. Retain failure cases.
* Use the limiting statement only to motivate the finite analysis. Keep the exact proof on GPQA, the practical rule, the restricted guarantee and the single-file audit central unless the next reviews weigh differently. No claim of a new general result in probability theory without checking related work.
