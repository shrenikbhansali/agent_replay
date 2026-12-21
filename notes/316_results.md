# What do we have to measure again?

05:27 UTC. [Design](316_writes_pre.md) · [raw costs](../results/skills/graphs/writes316_cost.csv) · [paired comparisons](../results/skills/graphs/writes316_paired.csv). Twenty-four independently replayed TaskBench development runs with seed 299. All use uniform practice. Each run includes 96 optimizer steps, 1,536 pairs and the two-exposure external objective. The agent's later requests can yield different approved episodes. There is a separate menu per request and the number of tools is supplied.

“Latest” reads current model scores for every approved comparison at every issue step. “Arrival” stores both endpoints of each newly approved comparison when it is first acquired. “Visible” uses scores already available while solving the requests at acquisition and substitutes the center for missing ones. “Center” always uses that constant for fitting the external policy. Deployment uses the current model and a new 96-item calibration per channel for every one of the four methods.

|Model, source|Rounds|Latest %|Arrival %|Visible %|Center %|Arrival−Latest, pp (95%)|Scoring tokens saved|All stream scores saved|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1B multimedia|4|62.59|62.12|61.66|62.36|−.46 [−2.07,1.14]|54.87%|36.89%|
|1B Hugging Face|4|47.12|47.12|46.84|46.13|.00 [−1.44,1.41]|43.45%|28.31%|
|7B multimedia|4|64.20|63.97|63.51|63.97|−.23 [−1.83,1.17]|55.70%|37.86%|
|7B Hugging Face|4|50.49|50.63|50.21|48.24|+.14 [−1.49,1.79]|48.63%|33.05%|
|1B multimedia|12|62.82|61.43|61.43|62.12|−1.39 [−2.56,−.46]|70.86%|66.40%|
|1B Hugging Face|12|49.09|49.37|48.52|47.12|+.28 [−1.41,1.99]|65.69%|61.70%|

Reported savings compare Arrival with Latest within the same domain and schedule. Scoring tokens count unpadded neural evaluation tokens **after the cached warm start**, through the training stream. They exclude gradient update tokens, CPU solves and final development grading. All stream scores include the full initial block, even those cached in advance. Task uncertainty resamples whole tool sets in 8,000 paired draws, conditional on a single training trajectory per arm. Multiple exploratory comparisons. There is no predeclared equivalence margin. A gap including zero cannot establish equivalent performance.

At four rounds, updates revisit only 768 calibration coordinates with Arrival, compared with 21,908 to 27,682 current-score reviews for Latest. At twelve rounds the corresponding totals are 2,304 versus 59,186 and 69,142. Much of the cost saving is also available by simply ignoring model scores when writing the external components. Relative to that cheap control the new scores help on Hugging Face, especially at 7B (+2.39 points) and over twelve 1B cycles (+2.25). Multimedia shows little advantage for recording them, and a measurable cost to using the historical estimates over twelve cycles. The next experiment estimates how much of a change in the language model can be measured on requests it did not train on.
