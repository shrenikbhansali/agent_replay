# Does training time alone explain reliance?

21 December 2026, 01:17 UTC · [Question and loss identity](802_pre.md) · [Checks](802_checks.md) · [Earlier design](787_results.md) · [7B](../results/program/805/olmo7/123/effects.csv) · [1B](../results/program/805/olmo1/123/effects.csv)

**No. Even when both views share a gradient step, the benefit of three examples on incoming ALFWorld games shifts 27.62 percentage points at 7B [24.66, 30.59].** All starting weights, inputs, answers, positions in the batch, per-answer mass, and total weight on each token at each optimizer step are identical across the five arms. Dropout is off. This supplies a test of the mechanism. The outcome changes chiefly because one version of training makes unaided play much worse.

## Completed games on newly introduced procedures

Each column counts wins among 1,260 incoming assessments. Each order contributes five transitions and each transition has 84 games. The same 504 games recur in different orders. Each game involves one model-selected routine and up to 50 actions by the same executor. A emphasizes the procedure tokens in the assisted view. M reverses this. V and U are corresponding arbitrary-position controls. B uses uniform weights.

| Training | 7B unaided | 7B assisted | 1B unaided | 1B assisted |
|---|---:|---:|---:|---:|
| A | 545 (43.25%) | 886 (70.32%) | 450 (35.71%) | 869 (68.97%) |
| M | 877 (69.60%) | 870 (69.05%) | 869 (68.97%) | 854 (67.78%) |
| V | 879 (69.76%) | 879 (69.76%) | 851 (67.54%) | 876 (69.52%) |
| U | 873 (69.29%) | 891 (70.71%) | 844 (66.98%) | 862 (68.41%) |
| B | 875 (69.44%) | 890 (70.63%) | 861 (68.33%) | 883 (70.08%) |

With A instead of M, 7B loses 332 wins without help and adds 16 with help. That gives −26.35 [−28.84, −23.85] and +1.27 [−0.08, 2.56]. The net shift of 348/1,260 comes to +27.62 points. At 1B the analogous changes are −419 and +15 wins, with a net shift of +34.44 points. The assisted policy in A fails to beat uniform B at either size. Uniform practice is a strong alternative when both views may be needed.

| Change in assistance benefit, percentage points | 7B | 1B |
|---|---:|---:|
| A − M, incoming | 27.62 [24.66, 30.59] | 34.44 [31.18, 37.90] |
| V − U, incoming | −1.43 [−3.00, 0.21] | 0.56 [−1.96, 3.07] |
| Paired difference of those shifts | 29.05 [25.82, 32.19] | 33.89 [30.08, 37.98] |
| A − M, earlier | −2.02 [−2.93, −1.12] | −2.87 [−4.51, −1.45] |
| A − M, incoming minus earlier | 29.64 [26.82, 32.54] | 37.32 [33.57, 41.35] |
| A − M on routine accuracy, incoming | 38.33 [36.67, 40.01] | 51.03 [48.55, 53.30] |

The earlier shift reverses sign and is much smaller. At 7B the three curricula produce +16.67, +29.76 and +36.43 points at introduction. At 1B they give +22.38, +39.29 and +41.67. Among 581 assessments with incoming goal triples absent from teaching (237 games), descriptive shifts are +25.56 and +32.14. Means give equal weight to curricula and then transitions within each. Intervals use the same 10,000 joint room draws as 787, conditional on training, curricula and the 55 development rooms. No counterfactual assessment is used to teach a new arm.

## Audit

Every policy and model size uses 1,823,457 input tokens, 35,078 target tokens and 1,993,857 padded positions summed over the 15 transitions. A assigns zero loss to 2,880 target positions. The learning rate and denominator are common to the paired views at every update. Relative to the earlier design we changed update order, within-step diversity and padding. On the 10,080 direct and assisted assessments of B, 1,429 calls change at 7B (822 wins change status, net +154) and 1,443 change at 1B (807 wins change status, net +139). These are raw counts over the stream. We cannot attribute the *difference between studies* to a specific optimizer property.

[Training](../src/matched803.py) · [Simulator](../src/paths804.py) · [Scoring](../src/score805.py) · [7B counts](../results/program/805/olmo7/123/overlap.csv) · [1B counts](../results/program/805/olmo1/123/overlap.csv) · [7B receipt](../results/program/805/olmo7/123/checked.json) · [1B receipt](../results/program/805/olmo1/123/checked.json). The next test [moves the procedure to a different output position](823_pre.md).

