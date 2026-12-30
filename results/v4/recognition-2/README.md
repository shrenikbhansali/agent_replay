# Recognition after verified training · development evidence

[Study record](../../../notes/V4_RECOGNITION_D0.md) · [Transfer tables](../../../notes/V4_RECOGNITION_TABLES.md) · [Decisions and job ledger](../../../CAMPAIGN_V4.md)

This directory contains aggregate development results. The published safe submission is unchanged. No files contain candidate text, original questions, individual scores or answer keys. Aggregate digests identify the private inputs. [The protocol](../../../PAPER_V4_EXECUTION.md) distinguishes development, native procedure and confirmation studies.

| Evidence | Main files | Interpretation |
|---|---|---|
| Data and models | [Preflight](preflight.json), [registry](registry.json), [MATH enrollment](enrollment.json) | Source and eligibility checks |
| Code, standard input | [Strings](code_screen_strings.json), [arrays](code_screen_lines.json), [recheck](code_failures.json), [exceptions](code_causes.json) | Separate feasibility panel with unresolved references |
| Verified MATH acquisition | [Bank 1](bank1/), [bank 2](bank2/), [ties](ties.json), [exposure](exposure.json) | Independent generation and display draws on repeated questions |
| MATH scoring | [Four draws](repeat.json), [length](length.json) | Distinct exploratory checks of the short generation budget |
| GenSelect archive | [Retained](retained.json), [rewrite](rewrite.json), [balance](balance.json) | Historical indices and a conditional count calculation |
| Isolated judgments | [Question substitution](public.json) | Unadapted readers on selected numeric pairs |
| Direct selection | [GenSelect](choice.json), [APPS](apps.json), [predictions](transfer.json), [order switches](transitions.json) | Counterbalanced solution order and numeric labels |
| One-call control | [Historical estimates](offset.json), [application](offset-eval.json) | Fixed log-odds correction, alternative calibrations and pooled scores |
| Compute | [GPU receipts](receipts.json) | Job states, elapsed allocation time per GPU, artifact digests and output totals |

### Reproduce aggregate calculations from a clone

From the worktree root, use Python 3.10 or later. The figure requires Matplotlib and NumPy. The table script checks the two-by-two decomposition and the acceptance fractions for the original and reversed numbering. No model weights or cluster are needed for these four steps.

~~~bash
python3 jobs/v4_recognition_balance.py | diff - results/v4/recognition-2/balance.json
python3 jobs/v4_recognition_transfer.py | diff - results/v4/recognition-2/transfer.json
python3 jobs/v4_recognition_tables.py | diff - notes/V4_RECOGNITION_TABLES.md
python3 jobs/v4_recognition_figure.py
~~~

### Recheck local execution on ICE

Use the linked code at this revision. The shared datasets, grade keys and raw outputs are deliberately absent from Git. The [D0 dispatcher](../../../jobs/v4_recognition_d0.py) prints status without arguments. It never releases training. Use the [receipt script](../../../jobs/v4_recognition_receipts.py) with `--end 8100511 --check` to examine GPU accounting for this batch. Without `--check` it verifies completed shard coverage and copies whitelisted aggregate objects after the CPU reducers finish. Use the job range only while Slurm accounting and the original local submission log are available.

Run [the synthetic checks](../../../tests/smoke_v4_recognition_d0.py) inside the ICE runtime. The GPU stages are [generation](../../../src/v4/recognition_proposals.py), [D0 scoring](../../../src/v4/recognition_score.py), [nested prefixes](../../../src/v4/recognition_length.py), [isolated public ranking](../../../src/v4/recognition_public_score.py), [crossed math selection](../../../src/v4/recognition_public_choice.py) and [crossed code selection](../../../src/v4/recognition_apps_choice.py). Each consumes fixed development exports. Follow the corresponding CPU report modules for the scoring definitions and sensitivity analyses.

The same random numbers may yield different samples with different batched floating-point kernels. Re-analysis of the retained draws and bitwise regeneration across GPU types are different reproducibility claims.
