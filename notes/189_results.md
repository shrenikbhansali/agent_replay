# Extract first, then train on the inferred preferences

[Plan](189_sets_pre.md) · [checks](189_sets_audit.md) · [1B paired effects](../results/cl/orderset_olmo1/full_effects.csv) · [7B paired effects](../results/cl/orderset_olmo7/full_effects.csv). CPU 7787476 and 7787513 validated 36 checkpoints per size including the shared initial and damaged parents. Reproduce the table with jobs/travel_strict.py orderset_olmo1 orderset_olmo7. One agent has 1,024 choices over 16 client-service combinations in the primary test. All subsequent training and inference uses one damaged adapter at a time.

Every repair method sees the original registry, the same names and fresh practice menus, two full target alternatives, a known distribution with four travelers prioritizing price and four prioritizing rating per service, and 256 updates. The four approaches use this information differently. Count marginalizes over the 70 assignments on each minibatch. Free merely requires either listing name. Exchange fits a random balanced assignment each minibatch. Fixed first scores both options for every customer on all 128 displays per service without making updates. It uses the four largest mean log odds in each service as the fixed rating-preferring customers for all training. The extra scoring pass costs about 344k nonpadding tokens, comparable in forward token count to one training pass over the choices. This differs from [185](185_results.md), which has access to none of the earlier identities or preferences during practice. The reported percentage on one display order is the primary endpoint. The strict population of paired prompts matches 185.

|Model|Trial|Per order|Both orders|Both histories|Strict|No badges|2nd cohort|16-menu read|Valid|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1B|Damaged|50.36|37.14|13.28|50.00|50.13|49.82|70.83|99.66|
|1B|Count|49.90|38.02|12.76|55.03|49.87|50.16|48.96|99.82|
|1B|Free|49.74|0.13|32.68|28.97|49.74|49.72|64.58|99.48|
|1B|Exchange|49.90|39.29|10.22|53.72|50.20|50.21|51.04|99.84|
|1B|Fixed|58.38|44.14|27.70|65.49|50.46|50.96|71.88|99.80|
|7B|Damaged|51.86|36.46|13.96|50.00|51.89|50.02|71.88|99.67|
|7B|Count|50.33|34.83|13.80|53.76|50.20|49.67|58.33|99.71|
|7B|Free|50.08|10.22|10.22|51.32|50.07|49.84|64.58|99.69|
|7B|Exchange|50.57|35.25|16.99|52.73|50.13|50.10|56.25|99.74|
|7B|Fixed|80.65|80.40|69.86|90.01|62.76|49.74|81.25|99.54|

**The main prediction failed.** Count is 1.53 points below the damaged baseline at 7B and 0.46 points below at 1B. It never beats Fixed on the mean for a split at either size. At 7B, Fixed improves over the damaged baseline by 28.79 points [19.78, 36.77], and over the initial acquisition by 8.77 points [5.57, 13.38]. At 1B, the gain over damaged is 8.02 [0.24, 12.79].

At 7B, actually executing the inferred [fixed table](../results/cl/orderset_olmo7/fixed.csv) with an exact simulator gets 78/96 (81.25%) right on these trade-offs. The 7B model follows these guesses on 99.30% of 6,144 choices after training, 99.57% on the 1,152 cases where the guess is wrong. Accuracy on those cases is 0.09%. At 1B the [table](../results/cl/orderset_olmo1/fixed.csv) gets 74/96 (77.08%) right but adherence after training is only 61.95%. These diagnostics join fixed.csv to old.csv by seed, history, domain and client. Profiles appear under many prompts, with at most 96 profile instances and only three randomized splits. No menu-level error bars.

There is a cost on simple requests. At 7B, Fixed drops exact success when only one option is available from 98.83 to 87.83%, and at 1B from 98.96 to 98.37%. When one listing wins on both price and rating it drops from 100 to 97.92% at 7B and 98.44 to 95.18% at 1B. This motivates guarding public constraints and checking what gets written into a reusable policy. Fixed differs from Count in more than one way, including pre-reading, pooling many menus, and hard choices. The contrast leaves open which explains the gain.
