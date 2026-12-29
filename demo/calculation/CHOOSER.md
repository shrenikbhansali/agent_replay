# Sharing or redrawing a random order

This companion to the calculation study uses numerical scores, training assignment coins and outcome flags. It contains no benchmark text, generated replies, model parameters or instance identifiers. The checks start from letter scores and binary grades. They cannot audit how a generated reply was graded. The main supplement gives the grading and intervention examples.

## Reproducing the comparisons

Use Python 3.11 or later with NumPy, from the extracted directory. Run with assertions enabled. For exact percentile digests use the NumPy version recorded in `decisions.json` and a single BLAS thread. Results can vary at machine precision across platforms.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c SHA256SUMS
python3 chooser_portable.py --test
python3 chooser_metrics.py
python3 chooser_portable.py --fast
python3 chooser_portable.py
```

The last command recomputes 10,000 paired resamples per comparison. Use `--match ms24-o37-paired` to check one set of students. The program prints the signed choice imbalance with AB and BA letter assignments, followed by the sign-adjusted accuracy and specific-error effects and the Shared minus Independent accuracy-gap effect. Calling `check_results(key, book)` with the parsed `decisions.json` returns the full results including the raw differences, accuracy levels and individual fits. The quick command uses 200 draws and skips interval digest checks.

## What is retained

1. The two primary choosers are Mistral Small 24B (`ms24`) and OLMo 3.1 32B (`o332`). Four others are diagnostics only. Each chooser file gives the letter scores for 1,139 pairs of successful but numerically distinct traces. Axes are problem, label mapping (AB or BA), candidate order (original or reversed), and statistic (A logit, B logit, log normalizer, largest logit, top token ID). `letters` holds the two token IDs. `coin` resolves an exact tie to a fixed expression in both displays. `sample` and `single` are the rows and scores in a separate batch-size-one check.
2. For the primary choosers, `shown` and `fresh` give the randomized displays and independent coins for each of three training seeds. The program recovers every choice and counts the actual target positions and source identities per treatment. In the paired case, both students' views of each question occur within a single optimizer update. Identities encode which expression's result sequence to teach. Every choice is between two prechecked solutions. Outside these 1,139 decisions, all arms use the same prompts and numerical replies. The complete training set has 5,088 problems.
3. A student file covers one chooser, writer (`o37` or `qwen3`), design and dataset. `mask` is problem by [hidden conflict, first generator correct, second generator correct, conflict]. `full` is fit by problem by arm by displayed order, for accuracy. `choices` restricts to hidden conflicts in that same shuffled order. Its axes are fit, problem, arm, position of the correct candidate and grade [correct last value, specific wrong value, correct entire trace, entire wrong trace]. The three arms are Shared, Crossed and Independent. A bad format does not match either value.
4. The sign used for every prediction is determined solely by the chooser with AB labels. Each metric resamples fits and questions independently, retaining both displays and all three training conditions. For anonymity all original row orders are private. Every fit mean and joint event count was checked against the originals before packaging. Percentile endpoints are recomputed in the released row order, so their Monte Carlo variation differs from the original calculation. `decisions.json` authenticates the recomputation. Never infer that the first-seed decision to run more seeds represents an independent replication.

If the screen on the paired experiment did not advance, the single-display arm is absent. Otherwise the single-display experiment has its own expansion decision. The archive identifies the number of fits and design for every condition.
