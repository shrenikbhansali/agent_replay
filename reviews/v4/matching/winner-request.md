Please review this technical submission supplement anonymously for ACL. The authors are deciding how to revise a manuscript. Evaluate only this argument and the evidence you can check. You are given the underlying mathematical argument, results, and the code of the checking program. The full matrices and compressed proof files are available in the authors' package but are too large for this message. Do not run tools or assume that a successful computation is by itself a theorem. Please treat this as a technical discussion without assigning overall manuscript scores. Aim for 850 to 1,250 words. Include a one-sentence statement that you would defend to an area chair.

## Submission

A secondary pair-accuracy evaluation in Preference Proxy Evaluations gives model scores on the same 32 generated answers per question-generator row. Each row contains five correct versus incorrect comparisons. Keep every correct occurrence in place. Permute opponents within side so every slot appears the same number of times on each side. Preserve the histogram of multiplicities of correct–incorrect pairs. Identify an assignment by its vector of five incorrect slot indices. Slot identities, even for equal strings, are the sampling units. Equal scalar scores pick the answer displayed on the right. The 13 common models and the benchmark responses and grades are fixed.

On the 512 GPQA rows (303 whitespace-normalized prompts), all 13! deterministic strict orders can already be constructed under these rules by using the scores to choose one common file per order. Independent uniform draws over legal assignments on each row give a probability below 0.000002 of a different strict winner by an exact union bound. We now ask a different question. Suppose an auditor could verify the **entire law on every row** is identical to that under independent assignment. Can this guarantee the same likely winner?

We obtain the following result. For **each** of the 13 models there exists a different joint distribution of common test files giving it **more than a 50% chance of finishing strictly first**, despite preserving each row's exact uniform law. Every model's expected pair accuracy is therefore exactly unchanged. This is an existence result with full score access. The leaderboard and even the loss probability for an individual model are computed on one random file. These laws cannot give all 13 models a majority chance at once. We have no evidence about actual misuse.

For the released runner-up, InternLM2 20B, the maximum probability of finishing strictly first is $2062481/2464560=83.6856\%$. Its chance of simply exceeding the released leader under independent draws is about 1.4 per million. It trails the winner Athene 70B by about 2.19 percentage points in expectation. With a required minimum lead over every rival of 0.5, 1 or 2 percentage points, corresponding to 13, 26 or 52 decisions, the maxima are 80.079%, 76.232% and 68.974% respectively, each under its own law. The 12 maxima for strict first among nonleaders range from 51.272% to 83.686%. With the same protocol the published runner-up's strict maximum is 91.236% on IFEval, 53.913% on MBPP+, 36.846% on MATH and 29.043% on MMLU-Pro.

There is a very simple score-blind dependence that goes the other way. Order the options lexicographically by incorrect slots. For one shared uniform number U in [0,1), use option floor(n U) on every row with n options. All 204 intervals give Athene at least a 12-decision lead on GPQA. The leader also wins throughout the other four tasks. If the number is instead shared only by rows with the same prompt, GPQA runner-up versus leader overtakes are about 1.35 per million. These two score-blind rules have different effects from the designs that target a particular model.

## Proof

Fix one target and one rival (the released leader). On row i write X_i for the target's surplus of correct decisions relative to that rival. Let E be the event of finishing at least k decisions ahead of **every** rival. For any fixed real numbers c_i with $\sum_i c_i<k$,
$$
P(E) \le \frac{\sum_i \mathbb{E}[(X_i-c_i)_+]}{k-\sum_i c_i}.
$$
Indeed, on E we have $\sum_i(X_i-c_i)\ge k-\sum_i c_i$, and positive parts upper bound this sum and are nonnegative elsewhere. The right side depends on the row marginals alone. This is an application of known ideas in extremal dependence and quantile aggregation (Puccetti & Wang 2015, Blanchet et al. 2024). Our contribution would be the finite applications and checkable sharpness, not a general theorem on dependence uncertainty.

For GPQA and k=1, choosing the zero-based floor(p n_i)-th largest surplus in each row, p as claimed above, yields the following counts at thresholds −5 through 5 in order. 4, 18, 32, 78, 130, 156, 60, 21, 8, 2, 3. The sum of expected positive parts is 2062481/7560. We report an exact upper certificate separately for every task and claimed margin. The optimization proposes thresholds, and the proof only requires the finite inequality above and attainment below.

To certify a lower bound p, specify complete winning files F each with probability w_F>0, where the weights sum to p. Repetitions are permitted. On every row i and every legal assignment j require
$$
\sum_{F:F_i=j} w_F\le 1/n_i.
$$
If p<1, subtract used frequencies from the desired uniform marginals and normalize by 1−p on each row. On the remaining mass draw independently from those residuals. This gives a joint law on complete legal files with every required marginal. The displayed files already win with total probability at least p. For the GPQA runner-up we use 12,653 files with weight 121/2464560 and 12,654 files with weight 42/2464560. All beat Athene by exactly one decision and every other model by at least 60. The upper certificate forbids any other wins after completion.

A quota table specifies the use count of each assignment per schedule. A fixed integer algorithm expands the table deterministically, first balancing the lead over the original winner, then balancing the remaining leads within ties. The checker evaluates the resulting option in every row of every file. The heuristic need not be optimal or generally correct. A success requires an explicit legal witness and the matching upper bound. A second program, using a different enumerator of legal opponents, scored 377,641 files including the sensitivity panels and 245,904 for the 12 GPQA nonleader strict tests. It checked for strict wins and exact capacity compliance and reproduced each upper bound.

## Questions

1. Audit the proof and reader-facing statement. Could any mismatch of quantifiers, tie conventions, dependence or capacities invalidate the conclusion? Check any arithmetic you can.
2. What is the strongest skeptical explanation? What one additional test would most change your assessment of significance?
3. Would you lead with the new result, the deterministic construction, or an alternative section on periodically renewing a test using just an incumbent success bit? The latter shows a systematic effect against the incumbent, reversal when the queried position is dropped, and a way to keep that pair fixed and redraw conditionally under a uniform starting law. Could these coexist in one eight-page paper?
4. Identify the highest-priority change needed to defend the new result to a skeptical ACL area chair.
