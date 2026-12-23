# Which earlier prompt survives answer deduplication?

[Plan](1112_pre.md) · [worker](../src/independent1112.py) · [initial three](../results/program/1112/three.json) 7892713 · [seven](../results/program/1112/all.json) 7892826. Development. Both scoring locks verify the original teacher approvals and recompute the choices from per-token scores. The first three were locked before any learner trained on this selection. Their three policies were checked in 7892712, 7892672, 7892687. The other four use checks 7892645, 7892646, 7892737 and 7892823. No results for the extra fits on those four were needed for locking.

## The full log from one teacher

Take every verified Mistral Small call, with no other teacher required to have succeeded. Keep one prompt per (practice request, current client, literal approved answer). In 489 of 512 map keys and 916 of 1,251 dialogue keys, both recorded earlier contexts lead to a duplicate answer. Choosing High means the earlier context in which the incoming learner assigns higher log probability to that exact response. Low does the opposite and Random uses the shared digest choice. No one has to identify a matching or conflicting client to implement these rules. Knowing the request key, current client and answer is still necessary.

| Learner | Maps High /512 | Maps Low /512 | Dialogue High /1,251 | Dialogue Low /1,251 |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 507 | 26 | 1,144 | 406 |
| Granite 8B | 504 | 29 | 1,191 | 359 |
| OLMo 2 7B | 511 | 22 | 1,159 | 391 |
| OLMo 2 13B | 507 | 26 | 1,183 | 367 |
| Phi-4 | 507 | 26 | 1,194 | 356 |
| Mistral Small | 511 | 22 | 1,211 | 339 |
| OLMo 3.1 32B | 511 | 22 | 1,162 | 388 |
| Random for every model | 259 | 259 | 799 | 799 |

Cells give the **number of agreeing examples retained**, including all singleton keys. Of the fixed responses, 22/23 on maps and 317/335 in dialogue already agree. Six dialogue requests within a current client had two different successful raw strings and both survive. The raw answer sequence stays the same across High, Low and Random. The training serializer normalizes eleven noncanonical outputs in each dialogue history.

In the first three models High keeps an average of 98.83% agreeing map records, versus 50.59% under Random. Across the seven the figures are **99.27% versus 50.59%, +48.69 points** before rounding. For dialogue they are **94.14% versus 63.87%, +30.27**. On flexible keys the higher score favors agreement on 3,404/3,423 map and 6,025/6,412 dialogue comparisons. These counts repeat requests across learners. No exact ties. In 1,090 map and 1,151 dialogue choices the gap is smaller than 0.001 nat per answer token, so changing the implementation can change some rankings.

The previous client's share can also change. In maps the mean frequency of the first previous client under High, Random and Low is 49.94%, 50.20% and 51.81%. On dialogue the corresponding means are 48.14%, 44.04% and 34.51%. This study gives up exact marginal control to test a simple retention rule. [1111](1111_pilot.md) isolates the pairing. [1113](1113_pre.md) measures the downstream effect of independent selection and compares it with keeping every success.
