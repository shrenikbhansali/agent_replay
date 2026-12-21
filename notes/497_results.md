# What does a dialogue agent gain from the previous action?

20 December 2026. [Plan](497_pre.md) · [anchor](496_results.md) · [OLMo receipt](../results/program/497/olmo7/one/seal.json) · [Zephyr receipt](../results/program/497/zd/one/seal.json). One training draw, 3731, per 7B family. All follow-ups in the selected 22 training-source databases are included, 996 in SParC and 956 in CoSQL. The same frozen earlier OLMo transcript is used for all readers. The earlier actor is allowed to make mistakes. Deployment conversations are never used to fit the reader.

## Exposure, use and value are different

D previously practiced producing SQL directly and M practiced with retrieved examples on [the same approvals](366_prompt_pre.md). These demonstrations came from a different study. No explicit program-calling training was given in this experiment. Values in the table are percentages of all follow-ups graded under our local execution matching rule. N has the current request only. T adds previous messages. Q has the earlier SQL and column names. A combines T and Q. J substitutes another record where possible. V adds the ability to call the prior result to A. The last two columns count programs calling the view and net additional correct submissions when the **same V output** is executed with the view enabled instead of disabled.

| Corpus | Reader | N | T | Q | A | J | V | Calls | Net correct from enabling execution |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SParC | OLMo D | 15.56 | 25.20 | 27.61 | 30.02 | 25.20 | 29.92 | 107 | 22 |
| SParC | OLMo M | 14.76 | 26.10 | 25.70 | 29.62 | 25.80 | 29.72 | 62 | 15 |
| CoSQL | OLMo D | 31.90 | 34.94 | 33.37 | 37.55 | 34.10 | 37.13 | 51 | 8 |
| CoSQL | OLMo M | 30.75 | 34.00 | 34.94 | 37.45 | 35.36 | 38.28 | 29 | 7 |
| SParC | Zephyr D | 21.49 | 32.73 | 35.84 | 38.15 | 28.11 | 39.26 | 3 | 0 |
| SParC | Zephyr M | 21.79 | 29.32 | 31.22 | 31.93 | 26.81 | 32.83 | 1 | 0 |
| CoSQL | Zephyr D | 40.79 | 44.35 | 48.64 | 47.49 | 43.31 | 47.28 | 3 | 0 |
| CoSQL | Zephyr M | 41.00 | 43.10 | 46.65 | 45.92 | 42.36 | 46.44 | 1 | 0 |

[OLMo calculations](../results/program/497/olmo7/one/draws.csv) · [Zephyr calculations](../results/program/497/zd/one/draws.csv). The V versus disabled contrast counts dependence on the execution path. It is easy to make this number positive by inducing calls that would fail with a missing tool. The improvement from **offering** the tool is V versus A. For direct OLMo, execution mattered for 30 answers across the pair of corpora, yet V yielded five fewer correct answers overall than A. For direct Zephyr the 11 additional correct SParC answers after offering the tool survive disabling it. A change in the prompt or decoding can therefore look like a tool gain. Zephyr generated only six calls across the two corpora, so it is a weak experiment on what a trained user of the tool could do.

## Primary result

The historical-program gain is A minus T in percentage points. The last column gives equal weight to each database. Intervals are pointwise, resampling databases 10,000 times and keeping dependent turns together. They condition on these actors and the fixed anchor. Corpus results share databases and are not independent replications.

| Corpus and reader | Gain D | Gain M | Difference M minus D, 95% interval | Equal database difference |
|---|---:|---:|---:|---:|
| [SParC OLMo](../results/program/497/olmo7/one/sparc_all.csv) | +4.82 | +3.51 | −1.31 [−3.45, +0.62] | −1.54 |
| [CoSQL OLMo](../results/program/497/olmo7/one/cosql_all.csv) | +2.62 | +3.45 | +0.84 [−1.76, +3.31] | +1.85 |
| [SParC Zephyr](../results/program/497/zd/one/sparc_all.csv) | +5.42 | +2.61 | −2.81 [−5.16, 0.00] | −2.61 |
| [CoSQL Zephyr](../results/program/497/zd/one/cosql_all.csv) | +3.14 | +2.82 | −0.31 [−2.64, +2.10] | −0.39 |

The earlier program gave useful information for every reader on average. The interaction with how the reader had practiced is uncertain. A second contrast between A and J suggests greater sensitivity to record identity for Zephyr D on SParC, where M minus D was −4.92 [−7.44, −1.84] points. This secondary result depends on corpus and comparison.

When the earlier answer was correct, D gained 7.75 and 8.27 points on SParC and CoSQL in OLMo, and 10.09 and 9.56 points in Zephyr. Following incorrect answers the gains were +2.65 and −0.92, and +1.94 and −1.47. Earlier correctness is correlated with task difficulty and language. The experiment never revealed it as a routing label. Restricting to the subset flagged as new final goals leaves positive mean D gains on both corpora for both models. These are still within-conversation follow-ups. Other planned splits, prompt equality, truncation and validity are in the same directories as the four linked tables.

**Decision.** Keep enabled versus disabled execution as a compulsory mechanism check. Put the next training effort into an interactive domain with repeated opportunities to acquire, call and replace skills. A benefit from reusing a past program within the same dialogue is insufficient evidence for acquiring a skill that transfers to new goals.

Generation [launch record](../logs/cl_serv497a_commands.txt). Receipt and grading jobs 7844827–7844830 used [the generation verifier](../src/service497.py) and [independent grader](../src/grade497.py).
