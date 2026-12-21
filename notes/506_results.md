# WebShop search changes which products appear

20 December 2026. [Plan](506_pre.md) · [comparison](../results/program/506/audit.json) · [ID audit](../results/program/506/support.json) · [index source](https://huggingface.co/datasets/Zoe-Mango/Vis-Skill-Dataset/tree/2f4002b36dcb3c8fae8f001d72302bc42b950d86/webshop) · [Princeton source](https://github.com/princeton-nlp/WebShop/tree/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd).

The full catalogue and human and automatic instruction archives matched the new release byte for byte. All 18 index files matched published digests. I used the original Anserini SimpleSearcher from Pyserini 0.17.0, the upstream 50-hit limit and pages of ten. The [reader](../src/index506.py) calls Java directly using the shipped library. For the first 16 queries it checks the document IDs against the stored JSON, matching the original WebShop code path. Prior Tantivy hits were re-run and reproduced exactly. No new rewards were used.

**256 training goals, 1,024 searches.** Each goal contributes four existing query forms. Each row compares the same query string. A restricted Lucene page drops products outside the earlier catalogue after retrieving 50 hits. The earlier Tantivy index was built on the restricted catalogue to begin with.

| Pair | First result matches | Entire first page in same order | Average shared IDs |
|---|---:|---:|---:|
| Published Lucene vs earlier Tantivy | 40.1% | 0.0% | 4.75 |
| Restricted Lucene vs earlier Tantivy | 45.6% | 0.0% | 5.47 |
| Published Lucene vs restricted Lucene | 84.4% | 37.1% | 8.08 |

On average 1.92 of the published first ten were excluded by the earlier catalogue rules. These figures describe complete retrieval stacks. The comparison cannot identify a pure tokenizer, corpus or algorithm effect. Queries within a goal are correlated. Page overlap says nothing about which policy will win.

**Additional observation after the comparison.** The release contains 1,181,370 searchable documents. A [full scan of the inverted document IDs](../src/ids506.py) and the raw product IDs found 1,181,436 raw rows, six skipped by the original identifier rules and 60 more products absent from the index. The 60 were all in the earlier restricted catalogue. No additional IDs appeared. This may be a consequence of indexing. Verify the official construction path before attributing a mismatch to the release. Keep source identity, index version, session order, price generation and filters in every downstream report.

**Decision.** The earlier [303 pilot](303_shop_pre.md) stays a diagnostic. For the agent experiment use the original search algorithm and interactive text interface, action by action. Validate against the simulator, including price and option-dependent rewards. Report differences from the official environment explicitly. A restricted private benchmark cannot support a claim about full WebShop performance.

CPU jobs 7845303 and 7845330. Local materials retain the [WebShop license](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/LICENSE.md) and the index source above. No public redistribution.
