# Sharing or redrawing a random order

This companion to the calculation study uses contingency tables of choices, training assignments and outcome flags. It contains no benchmark text, generated replies, model parameters or instance identifiers. The checks start from aggregate choices and binary grades. They cannot audit how a generated reply was graded. The main supplement gives the grading and intervention examples.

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

1. The two primary choosers are Mistral Small 24B (`ms24`) and OLMo 3.1 32B (`o332`). Four others are diagnostics only. Each chooser file gives a 4 by 4 contingency table (`cross`) covering 1,139 pairs of successful but numerically distinct traces. Rows describe choices when the first display slot is labeled A, columns when it is labeled B. In each, 00 and 11 are fixed expression identities across both displays, 01 means selecting the first position twice and 10 the second position twice. The decisions include exact ties resolved to a fixed expression by a fair hash. Counts, agreement, the signed imbalance in each labeling and the imbalance averaged over labelings can be recovered directly. The unforced letter rate, logit diagnostics and batch-size-one comparison are aggregate summaries in `decisions.json`. Original logits and individual choices stay private.
2. For the primary choosers, `coins` tabulates each AB decision type by first displayed ordering and independent coin for each of three seeds. The program expands the counts into anonymous examples to reconstruct the actual target positions and source frequencies. In the paired case both student views of each question occur within a single optimizer update. Identities encode which expression's result sequence to teach. Every choice is between two prechecked solutions. Outside these 1,139 decisions, all arms use the same prompts and numerical replies. The complete training set has 5,088 problems.
3. A student file covers one chooser, writer (`o37` or `qwen3`), design and dataset. `mask` is problem by [hidden conflict, first generator correct, second generator correct, conflict]. `full` is fit by problem by arm by displayed order, for accuracy. `choices` restricts to hidden conflicts in that same shuffled order. Its axes are fit, problem, arm, position of the correct candidate and grade [correct last value, specific wrong value, correct entire trace, entire wrong trace]. The three arms are Shared, Crossed and Independent. A bad format does not match either value.
4. The sign used for every prediction is determined solely by the chooser with AB labels. Each metric resamples fits and questions independently, retaining both displays and all three training conditions. For anonymity all original row orders are private. Every fit mean and joint event count was checked against the originals before packaging. Percentile endpoints are recomputed in the released row order, so their Monte Carlo variation differs from the original calculation. `decisions.json` authenticates the recomputation. Never infer that the first-seed decision to run more seeds represents an independent replication.

If the screen on the paired experiment did not advance, the single-display arm is absent. Otherwise the single-display experiment has its own expansion decision. The archive identifies the number of fits and design for every condition.

## Changing the chooser's labels

The follow-up uses the same two paired AB students per writer and learner seed as the shared-display arm of the primary experiment, one student for each judge. A and B occur only in the judging prompt. From the 4 by 4 contingency table the program reconstructs a matched pair whenever the chooser uses the same multiset of traces in both labelings. It computes the predicted direction of both comparisons before reading the student grades. The AB row order and each student's exposure to every pair stay fixed.

For files ending in `letters` the arm order is AB, Match, Other, BA. Match uses the BA assignment only on matched pairs, Other on their complement. The signed raw contrast compares AB to BA. The matched part averages AB versus Match and Other versus BA. The remainder averages AB versus Other and Match versus BA. Their sum is verified problem by problem in the corresponding linear averages. No sign prediction is credited for a zero difference in training. `letter_effects.py` checks known signs and pure interactions. The full replay verifies that the AB student grades are byte-for-byte identical to Shared for their overlapping seeds and prints the three unadjusted-for-direction contrasts in points. The follow-up has 24 comparisons per endpoint.

## Complete trajectories

Run `python letter_paths.py` to repeat the additional check for full sequences of numbers. It recomputes the factorial contrasts for the correct and erroneous calculation paths, verifies the joint comparisons on examples and prints the numbers of problem–fit instances with all four final or all four trajectory grades as predicted, followed in each case by the mirror count. The contrast on matching every operation is a follow-up to the final-value analysis.
