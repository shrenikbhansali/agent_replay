# Do both questions still have a clear referent?

28 December 2026, 23:19 UTC, before generating responses in the [relevance test](../../../prereg/v4_relevant_facts.md). Two author-side checks. Code requires disjoint content words under a fixed filter and neither numeric answer anywhere in either paragraph. An author-side coding agent then read the two original questions with their keys in each of the first 16 pairs per source sorted by `hx(r["source"])` in `fact_data.academic()`. Each pair is used for both target questions and statement orders. This is a check for problems with the inputs and labels. It has no independent human annotators and does not certify the other pairs.

| Source | Matched pairs | Sample indices, in inspection order |
|---|---:|---|
| SVAMP | 35 | 12, 29, 15, 23, 8, 20, 30, 34, 11, 26, 10, 2, 5, 1, 31, 24 |
| MAWPS SingleOp | 84 | 0, 17, 80, 8, 74, 51, 41, 64, 67, 25, 75, 16, 61, 31, 14, 19 |
| ASDiv | 64 | 35, 34, 31, 42, 55, 23, 47, 44, 28, 38, 45, 9, 27, 53, 29, 24 |

Each question in this sample points to a different topic in its paragraph pair. Several *original* questions still have weaknesses. On SVAMP pair 2 a grasshopper is said to jump farther than itself and the question asks about a frog. The keyed quantity cannot be derived as stated. Pair 1 assumes the number of beads originally held equals the number used. ASDiv pair 47 has garbled units for coin types and pair 9 changes the surface on which items sit. ASDiv 53 uses a name in a question after a body with only a pronoun. ASDiv 31 and SVAMP 1 begin mid-narrative. Some other items assume equal partition, zero container weight, or rectangular area without an explicit qualification. Topic disambiguation alone cannot establish semantic validity.

Retain all pairs and keys in the registered estimates. Also show a sensitivity dropping the union of the listed SVAMP (1, 2) and ASDiv (9, 31, 47, 53) indices. This is a small partial check on public labels. Excluding only inspected items cannot ensure that the others are valid. The synthetic panel separately ensures an exact arithmetic identity.
