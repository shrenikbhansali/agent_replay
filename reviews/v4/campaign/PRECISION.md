# Where the campaign can run out of evidence

These are arithmetic checks on the planning assumptions. There are no new student results. See the [formal protocol](../../../PAPER_V4_CAMPAIGN.md) for the actual paired simulation required before fitting.

## Can we measure both harm and preservation?

A large drop is easier to find than convincing evidence that balanced training preserved performance. For a simple paired binary difference let d be the fraction of changed grades and δ their signed mean change. Its variance is d − δ². An absolute mean change of eight points cannot occur with five percent discordance. Fractional scores require a full joint simulation.

For illustration take 192 conflicts, 10% discordance and two percent standard deviation across fit differences. Let f be a variance multiplier from shared problems, and k the number of paired seeds or balanced repetitions. A rough 90% half-width in fractions is

~~~text
1.645 × sqrt( f × (d − δ²) / 192 + 0.02² / k ).
~~~

| Example | k | f = 1 | f = 1.5 |
|---|---:|---:|---:|
| 8 pp ranking change | 3 | 4.10 pp | 4.84 pp |
| 5 pp writing change | 3 | 4.17 pp | 4.92 pp |
| No change for balanced training against base | 5 | 4.03 pp | 4.83 pp |

A 1.5 multiplier illustrates paired observations that all recur twice with correlation 0.5. The 192 count assumes two generators with 20% conflicts each on 480 questions. Actual overlap, covariance and discordance are unknown. Averaging over fits can reduce the variance in some comparisons. Under the illustration, the first two measurements can meet their respective width targets while an estimate of exactly zero fails to clear the −3 pp preservation boundary. The latter would be inconclusive.

For confirmation, a one-sided 0.0125 test of a one-point preservation margin with 80% marginal power at equality needs roughly 0.32 pp standard error under a normal approximation. With persistent 10% binary discordance this is about 9,500 independent pairs. This is an illustration of the difficulty, not a requirement of the actual clustered estimates. Measure eligibility and discordance, then estimate attainable precision before choosing a grid. A bank repeats questions. An optimizer seed repeats the training bank.

## How large must the natural association be?

Let s be the share of accepted one-pass examples with the passer first. Under the illustrative model where an eight-point loss at a perfectly predictive slot scales linearly with abs(2s − 1), a 2.5 pp loss would require about 65.6% first or 34.4% first. At the historical 535/1,054 it would be 0.12 pp. The model is a sensitivity calculation. It ignores conditional cancellation, token exposure, nonlinear learning and which content originally received which position.

This is why the revised plan uses the measured schedule before the large expansion, checks held-out exposure and tests the original logged schedule against both the base and the remedy. No field claim follows from an artificial extreme.
