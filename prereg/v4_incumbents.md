# If every reference model gets exactly the same score, has the test stayed the same?

28 December 2026, 08:19 UTC. After the [joint judge](v4_swap.md) grid and leadership checks. This is a new **score-informed possibility** question. It reuses fixed evaluations. The original all-model scalar GPQA construction is known. For six judges reading paired responses in both orders, the number of attainable strict winners on GPQA, IFEval, MATH, MBPP+, MMLU-Pro and the equal-task mean was 6, 6, 3, 4, 5, 5. No common-rank constructions or searches holding other scores fixed have been run on the six-judge data. Preserve the negative sign of the two primary variance results independently of anything here. There are no further LLM calls.

### Fixed data

- [Verified grids](../results/v4/matching/swap/joint.json) SHA-256 `77b763e376a6f4474d0c1b243d0373e72ace71e8d964917f75fc316f0840551a`.
- [Verified leadership](../results/v4/matching/swap/leaders.json) SHA-256 `425347c6a77230b8ce8ee9d273a2a15c823b18f60b0d2870547455af78dbe4fd`.
- The thirteen released scalar reward scores, under the PPE supplemental pair metric and original tie convention. These are the references. The six jointly scoring instruction models are distinct evaluation procedures. They read each chosen pair **both ways**. Use the same fixed A/B logit and tie rule as for the leadership analysis. Their assignment of opponents is identical to that of the scalar references.

### Question and tests

Can one preserve the exact score of **every reference** and still make any of the six new models win, or attain every ranking? Use the [existing constraints](v4_champion.md) on item, response, occurrence count, displayed side and pair multiplicities. Count winner and ranking possibilities on GPQA and IFEval first. On the other panels we already know a universal construction is impossible even without preserving the reference scores. Do not imply the result holds across all tasks. Give strict counts only, plus attained scores, gaps, number of shifts, and limitations when the margin is small.

1. **Unrestricted reference scores.** Repeat the [independent increments](v4_rank_space.md) search on the six judges. Try increments of two, then one, in integer units out of 20 per row. Seek a reversal separately. These are reference results.
2. **Fixed aggregate reference scores.** Constrain the totals of **all 13** to the released test's exact integer values. Try to construct all 720 strict rankings. In a sufficient construction choose a tied starting point and five independent increments per new model, each with no effect on the reference totals. Search for integer assignments directly if necessary. Also require a meaningful gap between first and second for a total reversal of the original order. Test the fixed gaps 0.5, 1, 2 and 5 pp. Report which are attained, excluded or unresolved. A trial that times out gives no exclusion.
3. **Stronger per-question restriction.** Condition on every reference's number of correct decisions on each question. Show what variation remains, including pairwise ranges and at least the attainable first-place models. This constraint could leave very few changes. An analytic impossibility here concerns this restriction alone.
4. **Reverse roles.** If feasible, also ask how much the released ranking can change when holding the six two-way totals fixed. This is exploratory.

All results are conditional on access to scores, with complete enumeration of legal options within each question. Validate every claimed assignment using exact integers after independent reconstruction from original pairs and endpoint scores. A feasible score-informed assignment says nothing by itself about average performance under random assignment, the validity of any official benchmark, or which model should be deployed. Do not release item choices, pair-level scores or raw data in Git. Provide a verifier and deterministic procedures with hashes and aggregate records.
