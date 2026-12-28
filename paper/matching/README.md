# Every Ranking from the Same Answers

[Research draft](matching.pdf) · [Standalone reproduction](../../demo/matching/README.md) · [Result cards](../../results/v4/matching) · [Input and exhibit digests](evidence.json)

**Scope of this version.** One supplemental PPE accuracy test on 13 original scalar models, an extension to three Skywork classifiers, and RM-Bench controls. A fixed-exposure test can put those 13 in any order on GPQA with a sharp five-point lead. A different certificate holds empirical committee difficulty fixed across all requested rankings. Optimizing an assignment can say very little about the probability of obtaining a reversal when the evaluator lacks scores. We give both results.

The [six joint judges](../../prereg/v4_swap.md) are a follow-up. The current draft gives the exact variance comparison and the check on scalar models. It makes no claim yet about the sign for jointly read responses. The empty section input `joint.tex` reserves the place for this result.

## Build from aggregate records

From this directory run the following.

~~~bash
bash make.sh check
~~~

This checks the arithmetic and digests, regenerates exhibits in memory, compares the bytes to the committed copies, builds the paper, rejects LaTeX or bibliography warnings and text overflow, and checks the position of the main sections. For a fresh set of local artifacts use `bash make.sh all`. For just the already prepared PDF inputs use `bash make.sh pdf`. Use Python 3.10+, NumPy and Matplotlib. Different versions, font availability or renderers can change PDF bytes. `python3 audit.py` independently checks the aggregate records with the Python standard library.

The typesetting dependencies are pdfLaTeX, BibTeX, the ACL style files, Times fonts, microtype and Poppler. `ACL_DIR` can point to a local ACL style distribution. The project's optional TinyTeX tree is placed first on the search path if available. No GPU or raw model scores are needed for the build.

## Evidence map

| Question | Protocol | Complete checks |
|---|---|---|
| Can any two models switch? What happens by chance? | [Original design](../../prereg/v4_ppe_matching.md) | [PPE](../../results/v4/matching/ppe.json) |
| Can a single model beat the whole field? | [Winners](../../prereg/v4_champion.md) | [Integer bounds](../../results/v4/matching/champions/check.json) |
| Can all ranks be requested together? | [Orders](../../prereg/v4_rank_space.md) and [margins](../../prereg/v4_rank_margin.md) | [Orders](../../results/v4/matching/orders/check.json), [spacing](../../results/v4/matching/margins/check.json) and [sharp lead](../../results/v4/matching/bands/check.json) |
| What if empirical difficulty is held fixed? | [Committee](../../prereg/v4_difficulty.md) | [Released totals](../../results/v4/matching/difficulty/check.json) and [common totals](../../results/v4/matching/exchanges/check.json) |
| Does an assignment transfer? | [Other models](../../prereg/v4_ppe_transfer.md) and [additional releases](../../prereg/v4_style_matching.md) | [Task holdouts](../../results/v4/matching/transfer.json), [frozen tests](../../results/v4/matching/external/witnesses.json) and [RM-Bench](../../results/v4/matching/external/style.json) |
| How should a new sample be measured? | [Variance](../../prereg/v4_pair_variance.md) and [second pass](../../prereg/v4_swap.md) | [Fresh draws](../../results/v4/matching/variance.json) and [two passes](../../results/v4/matching/swap/scalar.json) |

The protocols record when earlier results were available. A finite, checked proof needs no estimate of sampling uncertainty. Probability statements require a specified randomization, and generalization to different models or user tasks is an empirical question.
