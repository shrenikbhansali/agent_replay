# Correcting independent decisions and inferring a shared rule are different operations

[Protocol](192_nesting_pre.md) · [code](../src/cl_nested.py) · [OLMo 2 1B](../results/cl/nested_olmo1/pooled.csv) · [7B](../results/cl/nested_olmo7/pooled.csv) · [SmolLM2 1.7B](../results/cl/nested_smol17/pooled.csv). CPU 7786602. Every history and menu order, all three splits. Verified the loss-per-difference identity with an independent Hungarian assignment solver on 300 tests, including exact ties, and checked nesting on each actual input family. Common-order logits equal the independently saved measurements. No top ties in any reported column.

Scores are from the damaged model throughout. Each entry in the table is the percentage of request–history pairs for which the desired vector of decisions has greater total score than all remaining competitors. Each move to the right shrinks the set of possible decisions without revealing which entry is correct. Every history is always admitted. The true outputs can be used to evaluate the estimator because the public constraints are independent of the hidden correct entry.

|Model|Menu orders|Direct|Counts|Triples|Rotate|Displayed|All permutations|Entry per order|Single entry|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1B|1|1.40|32.88|36.88|46.55|48.08|54.75|68.78|68.78|
|1B|24|0.07|16.34|19.56|27.18|28.09|33.07|47.43|73.08|
|7B|1|3.35|49.90|52.93|61.82|62.53|68.00|77.21|77.21|
|7B|24|0.55|29.39|32.71|41.11|41.63|45.90|56.28|82.26|
|Smol|1|0|0.26|0.75|1.53|1.63|4.95|25.62|25.62|
|Smol|24|0|0|0|0|0|0|0.36|26.82|

Counts allows any 27 of each action in each order, matching the [oracle](191_results.md) applied separately. Triples allows any of the six permutations on each three-menu cyclic orbit. This is equivalent to allowing an omniscient shift in the direction of each output action separately on each orbit. Rotate requires the responses to rotate with the actions. Displayed additionally prohibits actions missing from a menu. All permutations requires equivariance under all six renamings and display validity. Entry per order uses independent entry estimates for each order. Single entry requires that one letter explain all orders, accounting for the changed letter positions. If the same offsets must apply across all orders, feasible fractions fall to 11.52% and 21.55% for 1B and 7B. Three observation vectors from one order can recover 61.56% and 72.66% overall. They use much less information than this diagnostic.

Single entry minus Triples at fixed order is +31.90 and +24.28 points. The prespecified contrast holds in every OLMo split (lowest +19.14). Across all orders, it is +53.52 and +49.54 points. A large contrast can also arise when chance is the best attainable entry accuracy. The SmolLM2 result illustrates why acquisition and absolute performance are necessary.

Strict requests where all four OLMo histories previously succeeded in one order and give their default now on *all* orders number 155 and 224 at 1B and 7B. Across all orders Triples succeeds on 12.42% and 25.00%, compared with 72.74% (451/620) and 90.18% (808/896) for a common entry. With no prior information a random entry gets 25% in this population. Every display is a repeated evaluation of one request, and the 24-order policy has extensive score access. This is a test of the restriction on feasible decisions. It does not measure the cost of an online implementation on arbitrary tools.
