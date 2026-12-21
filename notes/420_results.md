# The value of a weight update also reverses in tool planning

[Plan](420_graph_pre.md) · [SQL comparison](390_results.md) · [Additional study with two adapters](442_tool_replicas_pre.md) · [Public generation](../src/work420.py) · [One-bit selector](../src/rule420.py) · [Grading](../src/score420.py) · [Paired inference](../src/pool420.py)

**At 7B, giving the model solved examples during training reduces final accuracy by 2.54 points with three different prompts and increases it by 3.38 with repeated retrieval.** The change in its effect is −5.92 points [−7.61, −4.25]. Both comparisons have opposite signs on each of three optimizer and decoding draws. The size of the difference is similar in two tool domains, including when the number of plans that have a correct answer anywhere in the three calls replaces the result of the learned submission rule.

**At 1B the change is larger, but there is no sign reversal.** Training with examples raises accuracy by 1.20 points [−0.71, 3.14] with different prompts and 16.29 [14.00, 18.67] with repeated retrieval. Repeated retrieval with direct training suffers particularly low validity on this smaller model. In absolute terms, both ways of spending three calls are near 40.5% when trained with demonstrations.

### Task, learning and costs

The two domains are a Hugging Face tool inventory and a multimedia inventory. Each request includes a typed menu with four extra tools and the correct tool count. Success requires one submitted graph to have exactly the correct named directed edges. The learner checks tool availability, graph structure and type validity locally. It has no way to grade unsubmitted alternatives. There is no external execution of the proposed graph. Other valid graphs could receive no credit.

We use all 995 successful plans obtained by a previous 7B structured collector in 2,492 requests, plus 829 later one-bit verdicts for the learned selector. The same LoRA training targets and order are used for direct training (D) and training with three retrieved solved cases (M). Both learners can subsequently retrieve from those same 995 cases. We use three passes through the targets rounded to whole batches of 16. Every three-call procedure has a separately fitted rule for choosing among its outputs. We use only prior verdicts and public signals such as the tool types and execution validity for that decision. The model is OLMo-2 Instruct. No development answer enters the fitted decisions.

DMX is greedy with direct, retrieved and random-example inputs. MCE keeps the same greedy retrieval call and samples twice from that same input at temperature 0.7. Each spends three calls. DMG uses an untyped menu on the third call instead of the random demonstrations. DAB repeats the direct input. The fixed historical archive and 1,144 development workflows are identical across conditions. Rate means percentage of correct submissions. Have plan means at least one syntactically and structurally valid proposal. Reach means having at least one correct proposal. Prompt tokens are the sum over three calls, averaged over workflows and draws.

| Size | Calls | Train | Mean call % | Have plan % | Reach % | Vote % | Rate % | Prompt tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 7B | DMX | D | 47.48 | 83.36 | 61.19 | 56.41 | 57.58 | 1,438 |
| 7B | DMX | M | 44.28 | 83.94 | 58.71 | 53.23 | 55.04 | 1,438 |
| 7B | MCE | D | 46.03 | 72.09 | 53.32 | 51.31 | 50.93 | 1,656 |
| 7B | MCE | M | 49.95 | 80.51 | 57.28 | 54.40 | 54.31 | 1,656 |
| 7B | DMG | D | 48.21 | 83.22 | 60.78 | 56.06 | 57.69 | 1,175 |
| 7B | DMG | M | 39.58 | 83.13 | 56.67 | 48.19 | 54.20 | 1,175 |
| 7B | DAB | D | 48.12 | 80.04 | 56.09 | 52.94 | 52.65 | 985 |
| 7B | DAB | M | 34.48 | 74.71 | 43.39 | 39.86 | 40.68 | 985 |
| 1B | DMX | D | 24.69 | 70.75 | 42.19 | 39.04 | 39.25 | 1,438 |
| 1B | DMX | M | 29.13 | 78.41 | 44.00 | 37.12 | 40.44 | 1,438 |
| 1B | MCE | D | 17.84 | 43.33 | 25.41 | 24.18 | 24.21 | 1,656 |
| 1B | MCE | M | 34.38 | 74.62 | 43.07 | 40.38 | 40.50 | 1,656 |
| 1B | DMG | D | 29.41 | 72.38 | 42.42 | 39.16 | 39.42 | 1,175 |
| 1B | DMG | M | 24.63 | 76.34 | 41.03 | 31.64 | 38.96 | 1,175 |
| 1B | DAB | D | 32.28 | 72.99 | 41.64 | 37.73 | 37.91 | 985 |
| 1B | DAB | M | 18.64 | 66.20 | 27.56 | 23.89 | 24.62 | 985 |

Comparing the two coordinated choices directly, D training with DMX beats M training with MCE by 3.26 [1.64, 4.91] at 7B and gives −1.25 [−3.31, 0.70] at 1B. The other strong 7B policy is D with DMG. The claim here concerns how the procedure changes the value of the weight update. A method claiming improved overall performance must include these alternatives. Output lengths, truncation, and all eight procedures are in the linked tables below.

### Differences by domain

Each row is an M minus D training effect on submitted accuracy with two deployments. The third numeric column takes their difference. The last repeats the difference on reach. Intervals are marginal paired 95% bootstrap intervals over 470 and 391 distinct tool sets in the respective domains, holding domain shares at 711 and 433 workflows for pooled means. Average all three optimizer draws per workflow before bootstrapping.

| Size | Domain | DMX | MCE | DMX minus MCE | Difference in reach |
|---|---|---:|---:|---:|---:|
| 7B | Hugging Face | −2.62 | +3.42 | −6.05 [−8.32, −3.81] | −6.80 [−9.17, −4.46] |
| 7B | Multimedia | −2.39 | +3.31 | −5.70 [−8.26, −3.17] | −5.85 [−8.62, −3.11] |
| 7B | Both | −2.54 [−4.07, −1.04] | +3.38 [1.69, 5.09] | −5.92 [−7.61, −4.25] | −6.44 [−8.26, −4.66] |
| 1B | Hugging Face | +1.78 | +15.80 | −14.02 [−16.92, −11.10] | −14.96 [−17.94, −12.00] |
| 1B | Multimedia | +0.23 | +17.09 | −16.86 [−20.35, −13.29] | −17.32 [−21.00, −13.59] |
| 1B | Both | +1.20 [−0.71, 3.14] | +16.29 [14.00, 18.67] | −15.09 [−17.33, −12.82] | −15.85 [−18.16, −13.50] |

| Size | Draw | DMX | MCE | Difference | Difference in reach |
|---|---:|---:|---:|---:|---:|
| 7B | 4201 | −1.49 | +1.84 | −3.32 | −4.37 |
| 7B | 4202 | −2.62 | +4.02 | −6.64 | −7.25 |
| 7B | 4203 | −3.50 | +4.28 | −7.78 | −7.69 |
| 1B | 4201 | +0.52 | +14.86 | −14.34 | −15.04 |
| 1B | 4202 | +2.10 | +15.47 | −13.37 | −13.72 |
| 1B | 4203 | +0.96 | +18.53 | −17.57 | −18.79 |

### Interpretation

In the 7B SQL result the average accuracy of a single call rose similarly with both procedures and more successes were wasted on duplicates in DMX. Here much of the effect comes through individual calls. At 7B the difference in mean individual effects between DMX and MCE is −7.12 points, corresponding to 21.36 fewer correct attempts per hundred workflows. The number of duplicates is also lower by 14.92, leaving a difference in coverage of −6.44. The matched deployment interaction agrees across the two domains even though the accounting differs. This is evidence against a universal explanation based solely on increasing redundancy.

All figures are from adapted development data. The task domains share a learning pipeline, model family and prompting strategy. Their agreements cannot substitute for a true external test. The TaskBench reserve remains untouched.

[7B paired and domain estimates](../results/skills/graphs/work420/pooled_7/paired.csv) · [7B by draw](../results/skills/graphs/work420/pooled_7/seeds.csv) · [1B paired and domain estimates](../results/skills/graphs/work420/pooled_1/paired.csv) · [1B by draw](../results/skills/graphs/work420/pooled_1/seeds.csv). Six validation, choice and grading runs 7811171, 7811174, 7811148, 7811213, 7811214, 7811215. [7B pool](../logs/ed-sum4207-7811385.log) completed after correcting a standard library import in the failed aggregation 7811344. [1B pool](../logs/ed-sum4201-7811345.log) completed with the same script. No model, selector or source scores changed.
