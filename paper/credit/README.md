# Training on Two Right Answers Can Teach a Model When to Copy a Wrong One

[Read the manuscript](credit.pdf) · [Try the paired-grade example](../../demo/credit/README.md) · [Scientific plan](../../PAPER_V4_PLAN.md) · [Campaign evidence](../../CAMPAIGN_V4.md) · [Alternative paper on allocation](../v4/allocation.pdf)

Working paper, revised 28 December 2026. This is an alternative to the upgrade-allocation paper. Both use the v3 experiments with two solvers. The new focus is what a model does with right and wrong advice on problems it can solve on its own. The paper does not require new access to prior reserves.

## What the numbers mean

- [Six outcomes](../../prereg/v4_overrides.md) come from independently graded stored development calls. In one history the first passing training proposal gets credit. In the other it is the last. Only the treatment of ties differs. Both writers must solve the same item unassisted before a six-response event can count. The strict event was devised after the initial development screen. [Exact text](../../prereg/v4_literal.md) is a secondary analysis.
- The [common-order bound](../../prereg/v4_shared_order.md) measures the price of sharing a single presentation across these two different writers. It allows a common-order controller to know every potential outcome. It does not bound routing to another model, using deployment-specific logs, returning answers directly or querying multiple orders. The [calibration rule](../../prereg/v4_order_log.md) uses old ungraded traces. Its stated expected error runs over draws from the fixed available bank.
- The [source-label result](../../prereg/v4_cue_switch.md) requires sixteen outcomes per question and seed, with the generator assigned to Alpha switched for the second pair of fits. It balances target frequencies across mappings. The six-response test balances them in every microbatch.
- [Chronological Python](../../paper/v3/README.md) concerns a previously specified replacement contrast. The manuscript reads only aggregate results for that test. The public-list comparison combines recovered records for the initial OLMo pilot with a [second paired seed](../../results/v4/gs/exchange/) for both families. Shuffling only ties changes the OLMo gap in opposite directions between these seeds. The [new public-list study](../../prereg/v4_pass_exchange.md) fixes the set of passing positions.
- [Public SQL transfer](../../prereg/v4_crossover.md) uses [frozen writers](../../results/v4/crossover_lock.json). [Three-seed counts](../../results/v4/crossover/occurrence_sql_3s.json) give 665 crossovers versus zero mirror cases on 2,568 BIRD and Spider questions, with 305 distinct questions affected across two writer families. All four original SQL contrasts retain the predicted sign with multiplicity-adjusted intervals using the later seeds alone. The separate [eight-response comparison](../../prereg/v4_failed_choices.md) requires literal matches across both lineups in one seed. The APPS extension is still running. A cross-domain confirmation claim depends on APPS.
- [Public comparisons](public.tex) show that retrying without proposals on disagreement improves the original Qwen lineup over random order and hurts OLMo. Returning the screened proposal directly beats inferring which order the writer prefers across both lineups. These are estimates on public development sets.

## Rebuild and verification

Run from the repository root with Python 3, NumPy, Matplotlib, pdfLaTeX, BibTeX and the ACL style files available. The build finds the project's TinyTeX and ACL style resources, with an optional `ACL_DIR` override. The bibliography uses [shared references](../v4/references.bib) and [additional papers](related.bib).

~~~bash
bash paper/credit/make.sh verify
bash paper/credit/make.sh check
~~~

The first command checks numerical identities, source hashes and generated exhibits. The second also builds the anonymous preprint, checks its main length and rejects TeX warnings. Use the default build to refresh generated exhibits after a deliberate change. The deterministic figure check expects the same fonts and plotting library.

- [evidence.json](evidence.json) binds source artifacts and generated outputs with SHA-256 digests. No private questions, answers, adapters or raw generations are distributed.
- [audit.py](audit.py) recalculates the ceiling identity, intersection frequencies, control comparisons, agreement gains, historical sample counts and several earlier study results. It runs on tracked summaries alone. [exhibits.py](exhibits.py) rebuilds each figure and table.
- [Training audit](../../src/v4/check_credit.py), [writer analysis](../../src/v4/report_cross_development.py), [order comparison](../../src/v4/report_shared_order.py), [old traces](../../src/v4/report_order_log.py), [overlap](../../src/v4/report_overlap.py) and [labels](../../src/v4/cue_switch.py) require access to the development archive. [Unit tests](../../tests/) use synthetic and public aggregate inputs.

## Before submission

Complete the separately designed transfer study. Check reporter recovery on the public data before expanding the position claim. Show any failure on the new panels, compare to direct solver choice, preserve the distinction between the personalized and shared action sets, and recheck all model and data terms for release. The title and the strongest claims should follow these tests.

## Information in an evaluation record

[Appendix G](information.tex) checks what remains identifiable when the pairing between calls is lost. The [record design](../../prereg/v4_joint_information.md) and [individual paired counts](../../prereg/v4_joint_followup.md) use the development grades only. Run the independent proof checker with Python 3.10+ from the repository root.

~~~bash
python3 src/tiebench/check_joint.py results/v4/joint_information.json
~~~

[The released file](../../results/v4/joint_information.json) contains six-bit histograms and mathematical certificates. No solver, model, response text or question identifier is needed for verification. Each bit indicates whether a writer succeeded, in order of unaided, passing proposal in favored slot, then passing proposal in other slot. Concatenate the First triple and the Last triple. Under this encoding 110110 is a crossover and 101101 its reverse. The separate [optimizer](../../src/tiebench/joint.py) uses SciPy. [Tests](../../tests/test_v4_joint.py) compare it to exhaustive enumeration on small examples.

The [group formula](../../src/tiebench/categorical.py) recovers the limits for the two histograms alone and for all nine extra paired counts. It requires only the Python standard library. The paper build checks all 2,160 matching endpoints. [Exhaustive tests](../../tests/test_v4_categorical.py) check all 7,623 records from four observations, three types per writer and every partition of each writer's types. We [fixed a prediction](../../prereg/v4_joint_transfer.md) for which extra count transfers best before reading the new outcomes.
