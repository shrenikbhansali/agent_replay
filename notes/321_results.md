# A better model on its own can make a weaker team

17 December, 05:49 UTC. Exploratory results on filtered WebShop. [Evaluation protocol](321_control_pre.md) · [1B results](../results/skills/shop/compare321_1_319_tests.csv) · [7B results](../results/skills/shop/compare321_7_319_tests.csv) · [Paired change across sizes](../results/skills/shop/edit324_1x192_to_7x192_tests.csv).

The two training streams contain 3,000 requests each. They have disjoint target families. On each of 678 development requests the offline evaluator uses the policy from the other family pool. This grouping uses a private family identifier for analysis. The deployed actor cannot choose a policy from the hidden target. Every policy has also been evaluated on all 678 independent of this choice. Two of the development requests have a family absent from both pools. Each reader practices on the same schedule in four consecutive blocks with 192 total weight steps. Transfer learns the external correction from historical predictions and the change measured on separate requests without their outcomes. Latest remeasures the practiced examples. Arrival keeps all historical scores. Stack can learn the weight of the model as well. External receives the same labels as these arms and omits the language model altogether.

Each policy starts from the keyword search, the same four shortlisted products and a fixed procedure for choosing the options on each. After the allowed inspections the agent makes **one** commitment. We use the authors' simulator reward with local retrieval and public page data, restricted actions and a filtered pool. Exact success means reward one. The last column is squared probability error averaged across four detailed configurations, using separately verified controls. Lower is better. Other than the adaptive stopping column the denoted numbers of inspections are fixed.

|Reader and policy|Success at four %|Mean reward at four|Success at two %|Success with stopping %|Mean inspections with stopping|Brier|
|---|---:|---:|---:|---:|---:|---:|
|Fixed heuristic|49.41|.759|46.76|48.23|3.23|—|
|External only|52.80|.773|48.53|52.65|3.43|.1521|
|1B model only|43.51|.719|42.33|43.51|3.95|.2002|
|1B Arrival|52.95|.768|49.56|52.80|3.23|.1503|
|1B Latest|53.10|.767|49.71|52.95|3.36|.1511|
|1B Transfer|53.25|.768|49.26|53.10|3.34|.1509|
|1B Stack|53.39|.771|48.82|53.25|3.42|.1501|
|7B model only|47.79|.745|45.13|47.49|3.78|.1813|
|7B Arrival|51.92|.765|48.08|51.47|3.27|.1511|
|7B Latest|51.47|.766|48.67|51.18|3.25|.1526|
|7B Transfer|51.18|.765|47.05|50.59|3.19|.1532|
|7B Stack|52.21|.770|48.97|51.92|3.38|.1476|

### The differences

At four inspections 412 of the 678 menus contain an item on which the lexical configuration can score one. That is an observed upper bound of 60.77% for this restricted menu and option procedure, obtained with four diagnostic commitments per request. It is unavailable to deployed agents. Brier error covers all candidate choices. A good Brier score need not select the best candidate.

With 10,000 paired resamples of 221 target families, Transfer minus Latest is +.15 pp [−.60,.92] at 1B and −.29 [−1.57,.90] at 7B. Against Arrival, +.29 [−.49,1.13] and −.74 [−2.05,.45]. Against the fixed heuristic the differences are +3.83 [1.55,6.06] and +1.77 [−.84,4.36]. Against external-only, +.44 [−1.05,1.91] and −1.62 [−4.01,.82]. We found no evidence that the probe correction dominates simple alternatives. Transfer and Latest choose differently on 8.7% and 15.0% of requests.

The size comparison is an exploratory analysis after the 1B report. Going from 1B to 7B improves the reader alone by 4.28 pp [1.28,7.22]. It changes the complete Transfer agent by −2.06 [−4.11,0.00]. The paired difference of these changes is **−6.34 pp [−9.24,−3.48]**. Both systems include the same shortlist and fixed options. Mechanistically, moving to the larger reader with the smaller reader's external votes fixed changes accuracy by −.88 pp and replacing those external votes by −1.18 pp. Both intervals include zero. The difference between the reader gain and the system gain is not evidence that one size inherently needs less help. It also differs from the mixed difference between two specific learned external systems, +1.33 pp [−.32,3.02]. See [interaction study](324_results.md).

### Costs and limitations

The [1B charges](../results/skills/shop/compare321_1_319_cost.csv) and [7B charges](../results/skills/shop/compare321_7_319_cost.csv) cover the union of computations including offline grading. The actual decision at four inspections uses four detailed neural scores, zero for the fixed and external-only policies. Adaptive Transfer visited 3.34 and 3.19 items but used 5.81 and 5.53 neural scores because it also needed header predictions. The shared training trial table evaluated 11,997 and 12,000 configurations, including probes reserved for controls. Main methods use only the labeled 80%. All remaining cases with titles alone as well as after opening have pre- and post-practice predictions. One training seed, overlapping tasks and multiple exploratory comparisons preclude strong general claims. Driver jobs 7802118–21, CPU verification 7802286–89 and 7802351–54, action audits 7802367/79/95, reports 7802431–32. The 322 schedule will revisit this contrast.

