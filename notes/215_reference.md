# Memory as evidence for a subsequent native request

[Plan](215_reader_pre.md) · [source screen](213_results.md) · [metric summaries](../results/cl/note_qa_reference/mean.csv) · [splits](../results/cl/note_qa_reference/split.csv). CPU 7789831 checked the paired questions and the matching code. CPU 7789836 verified 3,056 unique reader inputs after deduplication, 1,108,576 tokens, maximum length 860. Each question allows at most two different opposite notes. Every case has one correct and one blank reference. Four rotations of the same shuffled option order give exactly one presentation per letter for each reply. H200 7789846 kept the 7B reader fixed with adapters disabled. CPU 7789914 evaluated the responses. The reader gets no user's name or name association. It sees only one proposed note, the user message, the four response texts and a generic instruction.

| Seed | True note | Opposite | No note | Longest | Word overlap with true note |
|---|---:|---:|---:|---:|---:|
|401|93.75|34.38|21.88|75.78|71.88|
|433|87.50|14.06|9.38|81.25|81.25|
|461|93.75|23.44|6.25|55.73|84.38|
|499|90.62|32.81|15.62|65.10|75.78|
|523|96.88|23.44|9.38|67.19|79.69|
|557|93.75|26.56|21.88|60.94|67.97|
|Mean|92.71|25.78|14.06|67.67|76.82|

The first three are averaged-logit choice accuracy. The mean single presentation gives 86.07% with the correct note and 21.2% without it. With an exact note 68.23% of requests got all four displays right. A blank prompt is a poor control on its own. The high quality of the supplied record and the considerable answer-length effect both matter. The fixed reader can use a clean note, a gain even over choosing the longest answer. No learned-record condition has yet been scored. The paired opposite condition swaps the writer, holding the alias and question fixed, with the true note in each history substituted for its writer's output. Percentages over 192 simulated users do not describe unfiltered PersonaMem-v2 or real customers.
