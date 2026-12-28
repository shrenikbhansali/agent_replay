# Sharing the shuffle in a published Best-of-K evaluation

**Decision on 28 December 2026.** Keep this as a boundary for the evaluation paper. The [locked question](../../../prereg/v4_curves.md) was whether a common shuffle in an existing evaluation changes which reward model one should choose. Across 13 common scorers, five tasks, and three statistics, the leader never changes. On one task we can resolve one reversal lower down the ranking. This falls well short of the criterion of a leader change on two tasks. The original pair-accuracy finding concerns another metric.

## What we compared

The [PPE scorer](https://github.com/lmarena/PPE/blob/d10a92f851655d2176a1a7bf2ac7d0ca70746ccd/utils/scorers.py#L16-L108) uses one permutation of 32 response slots per run across all rows and averages 100 runs. We replayed it on the [archived scores](https://huggingface.co/datasets/lmarena-ai/ppe-result-data/tree/e12638f5e3751057068947cae94afa75a6511cbe) and changed only whether rows share the permutation. Both designs have identical marginal expected accuracy curves, including ties. Retain repeated slots, the first maximum in a tie, pandas 2.2.0 parsing and the released handling of error scores. See [PPE `5.2.1](https://arxiv.org/pdf/2410.14872). No claim about the original random seeds or intent follows.

At budget $k$, a score block with $h$ slots strictly above it and $e$ tied slots wins with probability
$[\binom{32-h}{k}-\binom{32-h-e}{k}]/\binom{32}{k}$.
Average correctness within that block. The expected endpoint is therefore invariant. Squaring an aggregate oracle gap instead adds a variance term. Maximizing aggregate accuracy over budgets on the same draw can also depend on the joint distribution. Averaging binary squared errors across examples answers yet another question.

## Results

Numbers in the change columns give the largest absolute difference over scorers between shared and independent expected statistics. Loss is multiplied by 100. The last column counts resolved changes in pair ordering on the maximum. The three statistics pick the same top model within each row.

| Task | Rows | Leader | Loss × 100 | Maximum, pp | Endpoint, pp | Pairs out of 78 |
|---|---:|---|---:|---:|---:|---:|
| MATH | 512 | Athene-RM-70B | .005 | .207 | 0 | 0 |
| MMLU-Pro | 512 | Athene-RM-70B | .005 | .191 | 0 | 0 |
| GPQA | 512 | Athene-RM-70B | .004 | .167 | 0 | 0 |
| MBPP+ | 507 | Llama-3-OffsetBias-RM-8B | .006 | 1.299 | 0 | 0 |
| IFEval | 512 | internlm2-7b-reward | .009 | .182 | 0 | 1 |
| Equal task mean | 2,555 | Athene-RM-70B | .003 | .279 | 0 | 1 |

* On IFEval, Skywork-Reward-Gemma-2-27B relative to internlm2-1_8b-reward moves from −0.192 to +0.063 pp. Monte Carlo standard errors are 0.012 and 0.004 pp. A nominal MATH reversal is unresolved. The task mean has a distinct reversal, internlm2-7b-reward versus nemotron-4-340b-reward (+0.051 to −0.074 pp). It averages task-specific maxima. There are no loss or endpoint reversals.
* On MBPP+, Skywork-Reward-Llama-3.1-8B moves from 57.313 to 58.611 on expected maximum. Fixing the best budget in advance gives 56.147. Choosing a budget on the shared draw and evaluating that budget on a fresh draw gives 55.504. This distinction matters to score interpretation even with a stable winner.
* The largest MBPP+ maximum shift grows to 3.866 pp when aligning each row by answer length and drops to 0.130 pp on independent relabeling. A deliberately outcome-sorted positive control reaches 18.529 pp on GPQA. No secondary alignment changes any task winner. These interventions give no evidence that PPE stored responses by grade.
* No top-model change was observed in the 100-run block comparisons in either primary design, including independently rearranged blocks per scorer. This cannot rule out rare changes. The archived leaders agree. No fixed statistic with negligible variance disagrees by over $10^{-9}$. The largest absolute discrepancy in units of one simulated block standard deviation is 3.66. We did not recover the archived draws. Switching to the native JSON parser leaves all three summaries of expected curves unchanged.

## Reconstruction and scope

[Aggregate results](../../../results/v4/matching/curves/summary.json) include complete curves, every pair, the two other aggregation conventions, uncertainty, fresh-draw values, all alignments and ranks. Independent 10,000-draw pilots preceded 100,000 shared draws per alignment and task and 10,000 independent-row draws per task. These yield 1,000 and 100 nonoverlapping 100-run blocks. All scorers use paired draws for estimating contrasts. Reversals require opposite signs with both absolute gaps exceeding 4.636 Monte Carlo standard errors, a normal Bonferroni check across six panels, three metrics, 78 pairs, five designs and two contrasts. This describes numerical precision for the released finite files. It does not quantify uncertainty over new tasks or models. We leave the tiny MATH reversal unresolved.

Run on an allocated CPU node with NumPy 1.24.3, pandas 2.2.0, Python 3.10 and g++ with OpenMP. Use a clean results directory when starting from scratch. The [inputs](../../../demo/matching/ppe.py) pin both source hashes. The C++ replay is checked against Python and exact enumeration. Use `--verify` on the run and report commands to verify an existing reconstruction.

```bash
export PYTHONPATH=src:demo/matching OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
python3 -c 'import ppe, curve_run as r; ppe.ensure(r.RAW, download=True)'
python3 -m curves
for task in math mmlu_pro gpqa mbpp_plus ifeval; do
    python3 -m curve_run "$task" pilot
    python3 -m curve_run "$task" study
done
python3 -m curve_report
```
