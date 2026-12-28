# Uniform Shuffles Can Change Who Wins

[Read the paper](shuffle.pdf) · [Download the anonymous checks](audit.zip) · [Study decisions](../../reviews/v4/DECISIONS.md)

This draft asks whether uniform option order on every question protects the winner of a multiple-choice evaluation. It is a separate manuscript candidate from the [preference evaluation draft](../matching/matching.pdf). Treat them as alternatives while selecting the paper. The [writer manuscript](../branch/branch.pdf) is a separate research question.

## What is being measured?

A test is a single file. All models receive it. Measurements condition on the recorded responses under every permutation. The exact part is the calculation of marginal scores and pairwise gap probabilities. Simultaneous win intervals are bounds from the pairwise events. The recheck test uses exact integer binomial tails. Power integrates over the complete file and fresh checks and uses numerical probability bounds.

The original paper uses a six- and ten-model field on ARC-Challenge, OpenBookQA, a subject-balanced sample of MMLU and CommonsenseQA. Mistral was chosen after seeing grade-informed results on three panels. All win probabilities use a distribution, never a search over seeds. See [the original binding decisions](../../prereg/v4_without_keys.md), [three draws](../../prereg/v4_three_draws.md), [independent letters](../../prereg/v4_independent_letters.md), [two rechecks](../../prereg/v4_two_rechecks.md), [tie resolution](../../prereg/v4_fixed_support.md) and [partial rechecks](../../prereg/v4_partial_rechecks.md).

## Offline check

Unpack `audit.zip` into an empty folder. Use Python 3.10+ with NumPy and run the following commands inside it. No model or network is needed.

```sh
python3 two_rechecks.py
python3 order_check.py --subset every
python3 partial_power.py arc_six.json mmlu_six.json csqa_six.json openbook_six.json
```

Please see [the instructions](../../demo/matching/ORDERS.md) before applying the diagnostic to a new file. The archive includes all primary histograms, their digests and the verifier. Anyone with a comparable benchmark can construct their own histogram using `order_check.compress`. Evidence of a discrepancy does not reveal its cause. Reporting the independent sampler and reproducibly chosen seed is preferable to detecting a problem afterwards.

## Source build

The generation scripts read only tracked aggregate files. `evidence.json` records every input used in exhibits and hashes the generated tables and figures. For a build on this worktree run the following in this directory.

```sh
bash make.sh verify
bash make.sh check
bash make.sh review
```

The build uses Python, NumPy, Matplotlib, Poppler, pdfLaTeX, BibTeX and the ACL style files. Set `ACL_DIR` to an absolute directory containing `acl.sty` and `acl_natbib.bst` on other systems. `bash make.sh` regenerates the figures, tables and evidence manifest. The review build is in `build/review/shuffle.pdf` and includes ACL line numbers. The tracked `shuffle.pdf` is the reader version.

To change the contents of the archive, use [pack_orders.py](../../demo/matching/pack_orders.py) from the repository root with the histogram stems in the release. Independently replay and compare before regenerating the paper. Model inputs, prompts and answer keys stay on the research machine. The archive checks the computations from histograms and does not attest to upstream generation.
