# Retrieval on the 600 simulated action requests

[Plan](205_dense_pre.md) · [Aggregate](../results/cl/dolphin_rank/combined_mean.csv) · [By persona](../results/cl/dolphin_rank/combined_persona.csv) · [Per request](../results/cl/dolphin_rank/combined_cases.csv)

CPU 7788201, H200 7788230 and H100 7788231, CPU 7788236. Verified the two frozen encoders' weights, inputs and outputs and all 3,600 retrieval rows. Across 13,539 documents 204 inputs for E5 and 570 for MiniLM were truncated. No query was truncated by either encoder. Separate work on short excerpts truncates queries independently. Each method ranks within each persona's full archive. A hit means opening one listed source session. Even finding a source does not ensure that the system understands or uses it. No benchmark action scores.

| Retrieval | Hit at 1 | Hit at 16 | All sources in 16 | Mean reciprocal rank |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 27.33 | 70.67 | 59.00 | 40.30 |
| TF-IDF | 25.83 | 72.33 | 59.33 | 38.46 |
| E5 | 20.33 | 61.83 | 51.50 | 30.71 |
| MiniLM | 15.67 | 54.00 | 44.50 | 25.45 |
| BM25 and E5 | 27.83 | 73.33 | 62.33 | 40.39 |
| All four | 28.67 | 76.83 | 64.50 | 42.21 |

The two-method fusion exceeds both components on both pooled endpoints. It loses to BM25 at rank one for Morgan (28.5 vs 30.5) and rank 16 for Riley (74.5 vs 75.5). Four-way fusion loses rank one on Alex to BM25. There are only three simulated users, with 200 shared requests each, so these small differences cannot establish one best retriever for new users. Retain the prespecified two-method fusion for [206](206_ground_pre.md). At rank four, 296 queries have zero source sessions, 291 have one and 13 have two. Always trusting the top result succeeds on 167 of 600 (27.83%). Uniform selection yields 317 of 2,400 (13.21%). The maximum achievable by any reranker of those four is 304 of 600 (50.67%).
