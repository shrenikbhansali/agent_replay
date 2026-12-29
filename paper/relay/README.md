# How Position Bias Survives Two Rounds of Verified Distillation

[Reading copy](relay.pdf) · [Anonymous first-read copy](anonymous.pdf) · [Review log](../../reviews/v4/VERSIONS.md)

The paper follows a judge's option letters through two rounds of training on checked arithmetic. We keep the two-stage experiment, a matched test, the pairwise balance counterexample, a forecast with new judges, and the free-explanation and public-list boundaries. The [longer paper](../calculation/README.md) keeps the token intervention, program and workload studies, and more extensive controls.

The [additional test](../../prereg/v4_relay_channels.md) asks how much of the dependence arises from the positions assigned to examples with two correct solutions versus those with only one. The single-success group can carry an association because the teacher is more likely to pass verification in one order. The stronger joint criterion for larger effects on ties failed. The paper reports the complete comparison.

## Reproduction

1. Extract [channels.zip](../calculation/channels.zip) in a clean directory and run `python3 channels.py --write estimates.json`. The [guide](../../demo/calculation/CHANNELS.md) describes the assignment arrays, endpoints and resampling. The primary analysis uses 247 GSM8K, 181 SVAMP and 496 TabMWP disagreement questions. Training seeds recur across tasks.
2. The first controlled study uses [relay.zip](../calculation/relay.zip). The other analyses use [chooser](../calculation/chooser.zip), [sequences](../calculation/sequences.zip), [joint](../calculation/joint.zip), [order](../calculation/order.zip), [selection](../calculation/selection.zip) and [width](../calculation/width.zip). Use separate extraction directories. To inspect how the displayed position is counted, see [the audit](../../demo/calculation/JOINT.md).
3. [workflow.zip](workflow.zip) contains the [training driver](WORKFLOW.md) and a synthetic CPU test. The driver starts with locally prepared questions, proposals, verified traces and judge decisions. The study's private banks, generations and model checkpoints are excluded. The CPU checks do not rerun the GPU fits.
4. From this directory, run `python3 workflow.py` to assemble the driver from the source modules and test it. The optional `--records` argument needs the original runs. It checks retention and the 48 final schedules using saved token banks. It also checks the 12 schedules for the first transition. It does not regenerate tokens.
5. Run `(cd ../calculation && bash make.sh verify)` to check inherited exhibits. Then `bash make.sh check` reanalyzes the new assignments, regenerates tables and Figure 2, and builds the reading copy. `bash make.sh review` builds the anonymous copy in `build/review/` without changing the archived review PDF. Use Python, NumPy, Matplotlib, Poppler, TeX and the ACL style per [make.sh](make.sh). Keep the directory next to `paper/calculation` for the common figures, tables and bibliography.

The effects of 1.3 and 4.4 points answer two different questions. The former takes the magnitude of the mean signed accuracy effect across fits within a test. The latter measures magnitude within each fit first. We use 4.4 to describe remaining sensitivity for a single training run. Neither measures an accuracy benefit.
