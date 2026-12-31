# HELM Lite NQ enrollment and evidence controls

This implements the [HELM design](rank2_helm_design.md) before scoring or reading any HELM grade. The [reader](../rank2/helm_enroll.py) uses only the [masked stage](../rank2/helm_stage.py) inputs, flags and commitments for HELM. It checks staged input hashes for both modes, the same ordered IDs and exact normalized question and passage keys. It reconstructs both prompt strings byte for byte. The 31 system columns stay in staging order. Require all staged validity flags across both modes and all systems, including the three required grade fields' structural presence. Keep present empty answers and cases where the original generation request omits some of the item. Report both, plus the number of retained rows with identical generation requests across systems. The design's later grade checks still apply.

## Overlap and assignment

Normalize by Unicode NFKC, case folding and whitespace collapse. Exclude exact whole-question matches against any of the following nonempty prior inputs, even where the prior item itself was later excluded.

* LLMRouterBench origin queries and prompts in the selected system files for all nine scoring tasks, before item filtering.
* MIST25 system-input prompts for the indexed tasks, WMT23–25 source rows from the screened panels and WMT26 official source rows.
* AceMath enrolled question banks, quantized-verifiers item questions, RewardBench 2 source prompts and PPE question prompts.

Check text only. Report prior input counts, set commitments, and numbers of current questions matched exactly or closely per source. Counts across sources can overlap. A close match alone flags an item and does not exclude it. This is a text screen, with no guarantee against semantic duplicates, paraphrases, prompt contamination or memorization.

Compute linkage across the full aligned HELM rows before exclusion. Join any two rows with equal normalized questions or equal normalized passages. Also join close question pairs and close passage pairs. A close match uses identical nonempty sequences of Unicode word tokens (regular expression `\w+`) or at least 85% overlap relative to the smaller set of distinct contiguous word trigrams, requiring at least four such trigrams on each side. For passages use word five-grams, 90% and at least eleven. Use the question criterion for prior matches. Take transitive closure within HELM only. Excluded HELM rows can connect two retained rows. No prior records become linkage nodes.

Write `key(tag,x)` for SHA256 of the staging canonical JSON bytes of `[tag,x]`. A component ID is `key("helm-question-component",L)`, where L is the sorted distinct list of SHA256 digests of normalized questions in that component. Sort the G retained component IDs g by `(key("rank2-helm-nq-history-1",g),g)`. Take the first floor((G+1)/3) for history, all others for assessment. Retain all eligible rows in original order. Use identical components, allocation and rows in every bank. If G is below 600, report descriptive results only.

## Input banks

One line per retained item is a JSON array of the prompt string and an array of 31 unaltered answer strings. All conditions use the literal instruction below.

```text
Answer the question. Use the passage when provided. Give only the short answer, without explanation.
```

Append `\n\nQuestion: {question}` for Q. For E and W insert `\n\nPassage: {passage}` immediately before that suffix. No answer keys, system identities, demonstrations, graded fields or other generated answers enter the prompt.

| Slug | Answers | Passage |
|---|---|---|
| cq | closed | absent |
| ce | closed | own |
| cw | closed | assigned donor |
| oq | open | absent |
| oe | open | own |

## Donor assignment and uncertainty

Permute passages separately within each side. Each donor is used once and comes from a different primary component. Keep two-cycles and, for an odd count, exactly one three-cycle. Halt if this is infeasible. Choose swaps using only question and passage text on that side. This preserves the passage length distribution exactly within each side. Approximate per-item length matching and lexical separation cannot guarantee topic separation or the absence of the correct answer in a donor.

Measure passage length in word tokens with a minimum of one. A salient token has at least four characters or at least three digits if purely numeric, and occurs in the combined question and passage on at most 5% of rows on that side. For a possible pair with length ratio R (larger over smaller), cost is nearest integer to 10,000 times natural log R, plus 20,000 if a salient token in either question occurs in the other question or passage, plus 1,000 per distinct shared salient passage token up to six. Same-component edges are forbidden.

1. Sort by length and staging index. Reserve the middle row if odd. Pair adjacent remaining rows. If any pair is forbidden, sort instead by component, length and staging index and pair corresponding positions in the two halves.
2. For up to six sweeps over all pairs of pair positions in lexicographic order, take a strictly cheaper recoupling of the four rows whenever available. Compare the two alternatives by summed cost and then by the ordered tuples of staging indices as in the reader. Stop on an unchanged sweep.
3. If odd, insert the reserved row after the second member of the pair minimizing the sum of its two connection costs to the reserved row. Break ties by earliest pair position. Report cycle counts, length ratio quantiles and residual lexical collisions.

Keep the registered linked-component draws for the primary analyses. As an additional sensitivity for all contrasts involving W, join primary components along donor edges. Apply one shared multiplier per resulting component, retaining the original equal primary component mass and equal item weights within each primary component. Renormalize after multiplication. Use the same seeds, replicate counts and tail rules from the design on sorted joined-component IDs. Their IDs use `key("helm-wrong-component",L)` with the sorted unique primary IDs in each joined component. Share each draw across all arms of the contrast. Report the number and maximum size of joined groups. This accounts for reuse of donor passages conditional on the fixed mapping. It does not emulate reoptimizing a permutation on a fresh question sample.

## Files and gate

Run `python -B -m rank2.helm_enroll --self-test` for the synthetic test. After promotion of the staging manifest use the CPU wrapper with `python -m rank2.helm_enroll`. All outputs go to `$RANK_PRIVATE`. Only `helm_enroll.json` is aggregate. Promote it to `rank2/evidence/helm_enroll.json` before scoring. The five JSONL banks and `panel.ids` stay private. Call `rank2.helm_enroll.enrollment()` for the verified manifest and mapping. All mapping arrays follow the retained rows. Both `indices` and `distractor` use zero-based original staging positions. `select` is true for history. `groups` gives the primary linkage and `wrong_groups` the extra donor linkage. `questions`, `passages` are private normalized digests and `near_prior` is an overlap flag. Enrollment does not authorize reading grades.
