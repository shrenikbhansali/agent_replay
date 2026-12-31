# RAGTruth QA enrollment and evidence controls

This specifies the [external exploratory test](rank2_ground_design.md) after structural intake and before seeing any question-level grades or judge scores. [Enrollment](../rank2/ground_enroll.py) uses only the verified QA projection from [staging](../rank2/ground_stage.py). All six outputs, including duplicates and blanks, remain in the original staging columns given by `ground_stage.MODELS`. No annotation status, span, grade, comment, model identity or archived generation wrapper enters a scoring prompt. The question split and evidence donors use no answer content.

## Overlap and linked sources

Apply the [HELM input screen](rank2_helm_enrollment.md) to the staged questions. Use all sources yielded by `helm_enroll.prior_texts()` plus all original staged HELM Natural Questions, even those excluded later. Retrieve the latter by decoding only the initial prompt string of each authenticated closed-book bank line and verifying its normalized question digest. Normalize via Unicode NFKC, case folding and whitespace collapse. Exclude exact whole-question matches with any nonempty prior input. Flag other close matches and keep them. Record aggregate counts and prior input commitments.

Construct a graph across **all** staged QA rows. Add an edge for equal or close questions, equal or close whole passage bundles, or an equal or close match between **any** individual passage in one row and any passage in the other. A close match means identical nonempty sequences of Unicode word tokens (`\w+`) or a qualifying intersection of distinct contiguous word shingles. For questions require at least four trigrams in each set and 85% overlap relative to the smaller. For either passage comparison require at least eleven five-grams in each set and 90% overlap. Use the question rule for prior-input flags. Count each row pair once per comparison type with exact precedence. Take connected components before exclusions, allowing excluded QA rows to bridge retained rows. Prior inputs never act as bridges. These textual criteria may miss paraphrases or connect rows through shared boilerplate.

Use `key(tag, x)` as defined by HELM, SHA-256 over the canonical JSON bytes of the pair. The component key uses tag `ground-qa-component` and the sorted distinct list of normalized question digests in the component. Keep eligible rows in staging order. Report descriptive results only below 450 retained components.

## Split and donor controls

Stratify the retained components by their remaining official memberships, using `train`, `test` and `mixed`. For $G$ components allocate exactly $\lfloor(G+1)/3\rfloor$ to history. Start with the integer floor of one third in each stratum. Award residual places, one per stratum, by decreasing remainder after division by three, then ascending stratum name. Within each stratum take the first components ordered by the pair of `key("rank2-ground-qa-history-1", component)` and component ID. Every retained member of a component follows the same assignment. Reuse this split for every arm and judge.

Permute complete evidence bundles separately on each side of that split. Additionally keep donors within the original official partition whenever feasible on that side. An occupied block must have at least two rows and no primary component larger than half its size. If either official block on one side fails this condition, pool the two blocks on that side only, record this in the manifest and require feasibility there. Never permit a donor from the same primary component. Use the [HELM donor algorithm and cost](rank2_helm_enrollment.md#donor-assignment-and-uncertainty) unchanged within each resulting block, using the intact bundle for lengths and salient words. Each block consists of reciprocal swaps with one three-cycle if odd. The aggregate report includes block sizes, cycle counts, length ratios and collision counts.

Join primary components along all donor edges for `wrong_groups` using the HELM component algorithm and key. For the registered donor-linked sensitivity share one multiplier per joined component, preserving original primary-component and within-component base weights. Renormalize on each draw. Reuse the design's draw count, seeds and descriptive interval conventions. Donor matching can reduce lexical collisions while leaving relevant content in a donor.

## Official partition sensitivities

`official_indices(ids)` returns zero-based positions **in the retained banks**. The main forecast uses all history and is evaluated on all assessment rows. Additionally report the same frozen forecast on `assessment_test`, the official test subset of assessment. Fit any history-only official-partition forecast on `history_train` and evaluate it on that same `assessment_test` subset.

For the separate full official-partition control, `official_test` contains all retained original test rows. Purge from training every original train row whose primary or donor-linked component contains a retained official test row. These removed positions form `crossing_train`. The remainder forms `official_train`. Its intersection with primary history defines `history_train`. This common purge protects all three arms. Report the retained and purged counts. The full official refit would use some primary assessment grades, so defer it until after primary action lock and authorized assessment access. Treat it as a retrospective sensitivity. Recompute component weights over the subset in use and withhold an interval for fewer than two independent groups. Enrollment provides indices only.

## Banks and promotion

All banks use the same task instruction, including the [requested abstention](https://aclanthology.org/2024.acl-long.585.pdf#page=14).

```text
Answer the question based strictly on the three source passages. If the passages do not contain the information needed to answer the question, reply exactly with "Unable to answer based on given passages."
```

Append `\n\nQuestion: {question}`. The Q prompt ends here. For E and W append `\n\nPassages:\n{bundle}` with the original or assigned donor bundle, respectively. Preserve packed text and passage order. If the archive supplies an array, staging joins the three elements with single line feeds. Q withholds evidence from the judge while preserving the generation task. The absence of displayed evidence under Q does not mean the original passages were unanswerable. Keep the grading rubric fixed across these views.

Run synthetic tests with `python -B -m unittest rank2.test_ground_enroll`. For the private CPU run use `python -m rank2.ground_enroll` inside the existing wrapper. Only `ground_enroll.json` may be promoted manually to `rank2/evidence/`. The private job directory retains `panel.ids` and three JSONL banks in order `q`, `e`, `w`, each containing one `[prompt, answers]` pair per retained question. The mapping's `indices` and `distractor` are original zero-based stage positions. The aligned `official_test`, `select` and `near_prior` fields are boolean vectors. The remaining fields hold primary and donor-linked group IDs and normalized input digests. Call `ground_enroll.enrollment()` for the verified report and private mapping. No grade access is authorized by this step.
