# How to charge a flawless visit to the side information

16 December. [Prospective analysis](219_codes_pre.md) · [combinatorics](../src/visit_codes.py) · [exhaustive checks](../src/cl_codes_test.py) · [curves](../results/cl/visits/codes/cdf.csv) · [7B](../results/cl/visits/codes/olmo7/mean.csv) · [1B](../results/cl/visits/codes/olmo1/mean.csv). CPU 7790471, 7790485 and 7790486. CPU 7790463 stopped by the investigator to reduce an enumeration of ordered vectors to histograms in 7790471. The loss distribution of any continuation depends only on its histogram since the first step adds the same cost to the entire branch. Exhaustive over eight toy multisets, Boolean programs on raw requests, Kraft sums and a distinct-type identity up to 20.

## The reduction

Fix the trained policy, random coins, metadata, future names and queries. On the next visit consider the unique path getting only affirmative replies. A separating schedule makes *at most one* of the remaining behaviorally distinct customer types consistent with this path. Allow the identity of the true type to be revealed for free at the end of the visit, even to policies unable to resolve it. Then there is a single guess followed by complete feedback. This is the card-guessing problem of [Diaconis and Graham](https://mathweb.ucsd.edu/~ronspubs/81_16_feedback.pdf). Arbitrary policies can only do worse under the criterion of a completely flawless visit. In the present protocol a maximizing guess can be followed until the first rejection. All responses constrain the feasible type, including after the first rejection. Always propose from a still-feasible type. Eight unrestricted requests per service with at most nine configurations imply identification even if every such proposal is rejected. Thus this upper bound is attainable here. The reduction is exact for number of affected visits, not for total number of mistakes.

Let c be the multiset of multiplicities of the remaining types and c-j remove one copy of type j. Sum over types, including distinct types with the same multiplicity, never over labeled copies. The maximum number of histories with at most k affected visits is
~~~text
T(c,k) = max_a [ T(c-a,k) + sum_{j != a} T(c-j,k-1) ].
~~~
Use T(empty,k)=1 for k≥0 and zero for k<0. Likewise for 0≤x≤1 the maximum sum of x^K over histories, K the number of affected visits, obeys
~~~text
Z(c,x) = max_a [ Z(c-a,x) + x sum_{j != a} Z(c-j,x) ],    Z(empty,x)=1.
~~~
When n profiles are distinct, Z is the product of 1+jx for j=0,...,n-1 and T is the cumulative sum of its coefficients. With one repeated pair the count of histories is 20!/2 = 1,216,451,004,088,320,000. The mean optimum at zero information is 15.902 affected visits. T(c,2)=16,816. Any one of at most 2^b distinct programs chosen with b bits of advice can succeed on at most 2^b times this fraction of all assignments. This bound is a union bound for the uniform population. It is not a p-value computed from the six splits.

## One conditional code per serving policy

The ideal code mass assigned to any history with loss K given the policy and all side information is the mean of x^K/Z(c,x) for the twelve values x in the plan. These masses sum to at most one by definition. Consequently log2(N mass) is a pointwise ideal codelength saving compared to a uniform index of the same history. Negative values indicate overhead. With multiple orders of serving the same population, average the log gains, or use a code mixing *probabilities* across public schedules, which can do better. Never add gains on the same assignment. Code gains are conditional on supplying the policy. They exclude the costs of that policy and of the public roster. This is a description-length diagnostic, with no sampling assumption. It does not mean all of these bits occur in model weights only.

For uniform X over the N arrangements and an exogenous schedule S, the expected conditional code length bounds H(X|M,S). With β≥0 and x=2^(-β), this yields I(X;M|S) ≥ log2(N/Z(c,x)) - β E K. The supplied curve substitutes the *observed average K* into a bound for that hypothetical expected operating point. It is kept separate from realized conditional compression.

## Results with attention-only adapters

|7B after Shuffle|Mean affected visits out of 20|Mean conditional savings, bits|Bits using mixture over schedules|
|---|---:|---:|---:|
|Direct generation|20.00|−3.53|−3.53|
|Optimal anonymous strategy for total errors|16.08|−2.63|−2.03|
|Names shuffled before matching|15.81|−2.47|−2.08|
|Generated votes with reassignment|12.33|2.02|6.38|
|Additional override votes|8.35|12.91|20.30|
|Local centered rankings over remaining profiles|3.95|32.08|43.46|
|Fixed initial matching|3.00|39.85|39.85|
|Recompute after each visitor|1.55|46.95|48.32|

The corresponding 1B recomputation gives 3.50 affected visits and 34.62 bits. Both predictions hold in the mean over six splits. Gains per split at 7B are 38.63, 58.23, 44.75, 50.89, 31.00 and 58.23. At 1B they are 52.59, 31.81, 20.40, 34.66, 34.41 and 33.84. In 7B, even after stage C improves direct generation, matching yields only 37.62 and 33.09 bits for Familiar and Fresh. The maximum of this particular mixture is 58.23 bits at zero errors. The uniform index costs 60.08. Inspecting these outcomes leaves open whether the same holds for an independently randomized synthetic population, larger models and more than 20 visitors.
