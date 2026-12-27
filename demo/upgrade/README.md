# Which service should get a better solver?

Run a two-solver upgrade audit using binary grades. The only dependencies are Python 3.10+ and NumPy. You can copy [the single file](../../src/v4/audit.py) to any machine. No checkpoints, API requests or raw generations are needed.

## Try the counterexample

From the repository root, run the following commands.

```sh
python3 src/v4/audit.py demo/upgrade/history_a.csv
python3 src/v4/audit.py demo/upgrade/history_b.csv
python3 src/v4/audit.py demo/upgrade/history_a.csv --sample 32 --seed 19 \
  --observed demo/upgrade/history_a_trial.csv
```

The fixtures come from [an analytical example](example.py). Every old solver and reader gets 50% in either service and either position. The new solver gets 70% on each service. Upgrading only one service is affordable. When the upgraded solver is shown first, preferring service one over two buys 10 percentage points of total traffic under A and costs 10 under B. The roles switch when the upgraded solver is shown last. Pooling all diagnostics predicts zero difference between the two allocations. Run `python3 demo/upgrade/example.py` to regenerate the fixtures. These numbers are synthetic.

## Use your own bank

1. Choose two candidate positions, a fixed reader, a shared evaluation population and a grading rule. Generate the old primary, its possible replacement and the unchanged partner once per question. Score all three. Evaluate the old reader on both display orders, leaving everything else fixed. Use separate names for services you could actually choose to upgrade. Decide these names before measuring the upgrade.
2. Put one record per request in the population CSV, following the schema below. Keep failures. Use opaque service and question identifiers. Only these opaque labels and bits belong in the file.
3. Run a forecast. To also plan a paired trial, specify a sample size per service and an independent random seed chosen before inspecting any new reader outcomes. The tool refuses to overwrite a trial file.
4. Evaluate only the selected new inputs, in both orders, and fill in the two result bits. Preserve the service and ID keys. Pass that file to the audit with the same sample size, population and seed. Compare the population and selection digests with your saved plan. Keep sampling failures as failed attempts under your original grading rule.

```sh
python3 src/v4/audit.py bank.csv --sample 64 --seed 718 --template trial.csv > plan.json
# Fill in new_first and new_last in trial.csv.
python3 src/v4/audit.py bank.csv --sample 64 --seed 718 --observed trial.csv > report.json
```

| Field | Meaning |
|---|---|
| `service`, `id` | Jointly unique opaque labels. Use simple alphanumeric strings. |
| `old`, `new`, `partner` | Binary standalone grades for the incumbent solver, replacement and fixed partner. |
| `old_first`, `old_last` | Binary old **reader outcomes** with the designated solver shown first or last. These are final grades, even if the reader wrote its own answer. |
| `new_first`, `new_last` | Binary grades of the corresponding upgraded reader. These appear only in the trial file. |

## Read the output

The two entries of every gain vector correspond to putting the designated solver first and last. Output fields ending in `_pp` use percentage points. A positive allocation contrast means moving the replacement to the alphabetically first service helps. Allocation is defined for exactly two equally weighted services, regardless of their sample sizes. A tenfold traffic or cost difference requires changing this weighting and the decision. No policy is chosen automatically.

The four rates use displayed correctness cells 00, 01, 10, 11. Each question contributes both orders, so the counts are presentations. The conditioned forecast assumes the service's cell rates will still describe behavior after the swap. The pooled forecast uses the same table for all services. Unobserved cells receive the chance rate of a uniform selector. Changing generator style, difficulty or verification behavior can defeat either forecast. These are diagnostics without a coverage guarantee.

The trial reports both the **direct paired change** and an adjustment. The adjustment predicts the old reader outcome when the solver grade is unchanged, uses the relevant cell rate otherwise, then adds the sampled mean residual to the predicted population mean. With a fixed sample size, an independent uniform sample without replacement within each service and a frozen surrogate, each action's estimate is unbiased for this finite bank. The contrast standard error assumes independent samples across services. Shared or clustered sampling needs a different variance calculation. The empirical standard error can be misleading for small samples and rare errors. A zero estimate of uncertainty does not rule out unseen errors. Neither standard error covers training randomness, new populations, stopping based on results or selection of the best policy. Count grading and proposal generation separately from the reader calls.

## Resolve a decision with a stopping rule

The sequential mode compares the allocations on your **fixed finite bank**. It asks for batches of new reader grades and stops when a time-uniform confidence set identifies the better action. A pure selector can skip calls on which all eligible candidates receive the same grade. A writer can sometimes fix two wrong answers or spoil two good ones, so keep the default mode for a writer.

Run this self-contained example to see the two opposite recommendations under the synthetic histories.

```sh
python3 demo/upgrade/sequential.py
```

For your own comparison, install NumPy and keep [certify_cli.py](../../src/v4/certify_cli.py), [certify.py](../../src/v4/certify.py) and [audit.py](../../src/v4/audit.py) together. Prepare the population CSV above for exactly two services and one fixed reader. Choose a slot in advance. Use a separate, new directory per decision.

```sh
python3 src/v4/certify_cli.py bank.csv run1 --start --slot first --pure
# Fill in only the new_grade column of the requested CSV.
python3 src/v4/certify_cli.py bank.csv run1
```

1. Include `--pure` only if the reader **must return one of the two displayed answers** and both grade bits correspond to what the system actually returns. Omit it for general readers. Use `--cut` at startup to decide where to keep the original model when making a cut. The default determines which service should receive the replacement.
2. Keep the solver outputs, grades, reader, software, order choice and exact decoding fixed. IDs in each requested batch indicate the new reader calls to run. Grade these outcomes by the original rule, keep all rows in order, then repeat the second command. Do not use an easier subset or restart with another seed. Incomplete runs are undecided. The default uses an independently generated seed.
3. On completion, `favored` names the preferred service, or is null on a tie. The interval `[low, high]` is in accuracy units for service one over service two, sorted by name. Multiply by 100 for percentage points. `calls` counts new reader evaluations only. Batches and their digests stay in your local folder. Keep this folder private if identifiers are sensitive.

The default error allowance is 0.05 for **one** decision, over the independent random order of a fixed list of potential outcomes. For several decisions set smaller per-run allowances in advance with `--alpha`. The confidence sequence does not address mislabeled items, different scoring from run to run or transfer to a new population. The [protocol](../../prereg/v4_certification.md) gives the likelihood ratio and the limits of the guarantee, following [Waudby-Smith and Ramdas](https://arxiv.org/abs/2006.04347). The Python function `certify.audit` accepts an evaluation callback for larger systems.
