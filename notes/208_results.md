# Cost of re-acquisition after continual learning

16 December, all six seeds of the attention-only comparison. [Model execution](197_results.md) · [local agent](198_harness_pre.md) · [population check](200_blind_pre.md) · [joint agent](208_joint_pre.md). CPU 7789475 and 7789523 checked 1,920 agent panels per model, CPU 7789474 and 7789518 verified 48 model observations and 2,703,360 visits per size across schedules, stages and policies. These repeats evaluate conditional expectations with shared queries. They do not increase the number of training seeds. The public schedules and information available to each competitor matter.

## Without a list of profiles

On original clients after Shuffle, replacing implicit fields in valid drafts from the centered scores on four separate exercises per service lifts 7B from 26.60% to 55.73% (+29.13 points), and 1B from 23.96% to 48.33%. Raw ranking gets 28.33% and 26.46%. Centering is a strong control. Using one probe gets 50.42% and 44.69%. In the [198](198_harness_pre.md) feedback test, the average cost over 16 calls to one service drops at 7B from 4.339 mistakes using fixed centered scores to 0.708 with updates, compared with 2.000 from uninformed revisions. At 1B the costs are 5.080, 0.838 and 2.000. The benefit holds without any stored profile, given a registry of pseudonyms, the finite schemas and simulated probes.

Against an anonymous policy with the service histogram and foreknowledge of the exact sequence, the matched [200](200_prior.md) comparison gives 0.709 and 0.840 vs optimal 1.507. All six paired differences at both sizes favor the updated model's scores. However, this is only a local comparison. Someone able to guess a specific individual's settings from two possible linked alternatives would need just 0.5 mistakes on average in the paired game. And a policy able to use correlations among services, future requests and the joint profile list does much better over 64 calls.

## With an unlinked list of complete profiles

| Evidence and rule | 1B cost | 7B cost | 1B whole profile (%) | 7B whole profile (%) |
|---|---:|---:|---:|---:|
| No list, centered scores, separate services |3.334|2.810|5.00|5.00|
| Anonymous optimum, entire list |1.680|1.680| | |
| Individual scores, consume resolved copies |1.547|1.435|30.09|32.86|
| Centered individual, consume copies |0.469|0.274|67.95|80.27|
| Fixed matching, update within each visit |0.467|0.204|69.17|85.00|
| Recompute matching across visits |0.242|0.097|82.48|92.26|
| Correct stored links |0|0|100|100|

Costs are mistakes per customer visit of 64 simulated calls after Shuffle. Whole profile is correct before any feedback from this customer. It can benefit from previous visits except in the fixed and separate conditions. [Precise information assumptions](208_prior.md). The exact anonymous optimum accounts for learning from earlier customers and all within-customer correlations. A policy guessing perfectly linked settings without having to learn will dominate this game. Separate-service centering does not beat the stronger anonymous benchmark.

| Model and cost |101|137|173|191|227|257|
|---|---:|---:|---:|---:|---:|---:|
| 7B revised matching |0.174|0.000|0.100|0.060|0.246|0.000|
| 7B saved vs optimum |1.475|1.676|1.569|1.638|1.432|1.707|
| 1B revised matching |0.038|0.240|0.470|0.203|0.231|0.271|
| 1B saved vs optimum |1.610|1.436|1.200|1.495|1.448|1.436|

The 7B procedure meets the forecasts on whole profiles, saving over the population optimum and saving over individual raw scores. It uses 1,920 full-response likelihoods and a list containing precisely the 20 original profiles, with names erased. Across visits, recomputing the match costs 0.107 fewer mistakes than freezing it in advance. It repairs 7.67% of initially incorrect full predictions as a fraction of **all** visits, but also breaks 0.42%. The corresponding 1B rates are 14.63% repaired and 1.32% broken.

An exploratory reversal merits further tests. Familiar practice after Shuffle substantially improves free generation. Yet the matched policy's correction cost goes from 0.097 to 0.193 for 7B, increasing on five of six splits. At 1B it goes from 0.242 to 0.360, with three increases in six. This was observed while examining all conditions. The seven-projection training data share assignments and text with this study, so they test robustness to training choices, not independence of data.

[7B local score table](../results/cl/blind_olmo7/mean.csv) · [1B](../results/cl/blind_olmo1/mean.csv) · [7B complete visits](../results/cl/visits/olmo7/total_mean.csv) · [1B](../results/cl/visits/olmo1/total_mean.csv) · [cost by seed](../results/cl/visits/olmo7/total_splits.csv) · [changes across visits](../results/cl/visits/olmo7/effects_mean.csv).
