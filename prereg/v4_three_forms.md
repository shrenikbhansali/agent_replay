# What if the evaluator only grades a few alternatives?

**28 December 2026, 16:12 UTC.** We know the complete PPE coin results and some individual multiple-choice accuracies, including a tight cluster near the top of ARC-Challenge. Full multiple-choice reports and the vertex bounds have not arrived. This study concerns a new limitation of the score-aware stress test. It previously required all of the designated model's grades. How many evaluations does the effect actually require?

## Three forms

For each row independently draw three legal choices with replacement, uniformly. Use only the designated runner-up's grades to rank them on that row. Break all ties uniformly. Put the lowest graded choice on the same form across all rows, and the other two in independent random order on the remaining forms, separately on each row. Give everyone one common form, drawn uniformly. Each candidate occupies exactly one form per row, including repeated choices. Thus each row has exactly the original uniform law marginally. This is a model-informed way to organize test forms. An observed file from this mechanism does not by itself prove that anyone used such a procedure.

Separate three questions.

1. Does one uniformly chosen form put the designated runner-up strictly first with probability over one half?
2. What is the probability the runner-up wins on **both of the two higher forms**? Randomization of each higher form has the same conditional distribution, and the events need not be independent. Give the lower bound by a union bound and the smaller of the upper bounds. If this probability itself exceeds half, most sets of forms give the runner-up a majority even before choosing a single form. Compute analogous bounds for more forms, including the probability of a majority by a first-moment argument. If needed, sharpen by the bivariate distribution against one rival.
3. Is it necessary to sample new proposals or use fully observed alternatives? Compare a prepared bank sampled without replacement, or all options where the set is smaller. Preserve uniformity within each branch cutoff, and over the initiating random bank. State the probabilities for a fresh experiment. Conditioning on a single fixed bank changes the unconditional row distribution.

## Fixed scope

Use the same original 13 and joint six PPE panels over all five tasks, with the same designated runner-up on the released file. For the multiple-choice study use both fixed rosters, the leader and runner by exact mean, all tasks, both supports, all rows and both filters. Never choose an ordered pair based on the answer. Evaluate three draws as primary. Include 2, 6, 12 and 24 as a fixed curve at the same heads probability of two thirds. For 2, use exact fractional splitting of a tied cutoff or a partially used rank. For 6, 12 and 24, the bottom third are assigned to the shared hard forms and the others to the remaining forms. Use uniform random assignments inside those two sets of forms, independently across rows. The curve need not be monotone. Give exact conditional pairwise tails, simultaneous bounds and arithmetic joint-mass checks, including for small supports, repeated grades and constant rows. Use a possible lead of at least one percentage point as a secondary check on the GPQA example.

**A comparison with the same actual draws.** Independently permute the slots within every row across all the forms with no grade information. A single uniform form then follows the independent law, even though the bank and the expected model scores stay identical. When the three choices were drawn with replacement the three baseline forms are independent. With or without sorting, averaging the three recorded scores for each model would yield the same mean for that realized bank. Where useful, also study the average-score winner or the number of forms won. Report numerical evidence as conditional on a finite score table. This analysis does not require training any new scorer.

## Interpretation

The assembled-form construction uses a designated model, correctness grades, and the ability to coordinate across prompts. The per-row scoring cost is an upper bound, as a scalar response scorer may reuse all answer scores and exact repetitions need only one grade. If three draws fail, report the failure. Identifying the first value on a fixed curve that succeeds does not establish a minimal budget. Include score-independent control designs already specified in the main plans.
