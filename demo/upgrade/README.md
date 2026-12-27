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
