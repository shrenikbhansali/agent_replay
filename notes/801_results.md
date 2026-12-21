# A stronger retriever puts the right skill within reach

20 December 2026, 23:59 UTC · [Design](800_pre.md) · [Frozen rankings](../results/program/800/sealed.json) · [Rollout and final results](../results/program/801/means.csv) · [Paired differences](../results/program/801/effects.csv)

Every tool in the four-stage STE panel has the same two saved demonstrations under every policy. The original word-overlap baseline uses binary features. E5-base-v2 ranks demonstrations by the cosine between embeddings of the incoming request and the saved request. We use the local [E5 checkpoint](../env/e5base.json) identified before scoring. This test measures which **demonstrations** the agent can see. A correct example in the prompt does not guarantee the model will use it.

| Retriever during rollout | Correct tool first | Tool in first two | Exact call first | Exact call in first two |
|---|---:|---:|---:|---:|
| Word-set cosine | 68.15 | 77.09 | 31.01 | 35.38 |
| BM25 | 77.99 | 85.76 | 34.94 | 39.81 |
| E5 | 88.54 | 93.30 | 41.47 | 44.89 |
| Rank fusion | 86.47 | 92.48 | 39.17 | 44.14 |

The table uses percentages across 1,792 release-specific requests, 800 distinct. Average the three releases equally and APIs equally within each. Archive entries cover the full call on only 46.09% of this population. E5 is close to that ceiling on two retrieved examples. Switching from overlap to E5 gains 16.21 points [10.83, 22.08] for the correct method among the first two and 9.51 [5.24, 14.31] for an exact call there. The 10,000 paired draws resample APIs within their introduction releases.

**On 608 incoming decisions**, E5 offers the right tool in its first two demonstrations 88.85% of the time, versus 72.33% for word overlap. Of the 116 new decisions requiring a previously unseen, nonempty call, 86.90% have the right tool represented, averaging within release and represented API. No exact answer is stored for those decisions. On the 1,184 earlier assessments, the overall method hit rates are 95.16% and 78.68%. The final 800-query scores for E5 are 89.75% for the tool and 41.00% for the complete call somewhere in the top two.

The [encoder job](../logs/ed-encoder800-7856537.log) processed 49,943 query tokens over 2,000 unique requests and 2,530 passage tokens for 100 stored examples, without truncation. The final document vectors occupy 307,200 bytes, excluding model parameters and archive text. The [scorer](../src/hits801.py) reproduced the word baseline on every assessment against earlier deployment logs. E5 should be included in training as well as inference. It could help the model learn new actions or cause it to rely more strongly on seeing the right example in context.
