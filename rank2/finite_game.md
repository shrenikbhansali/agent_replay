# Finite-panel value of knowing the schedule

This is a retrospective calculation on the 30 development panels used in
[round_primary.py](round_primary.py). It answers two different questions.
How much can exact schedule information matter **on these items** if all menu
means are known? How well do adverse schedules and judge choices learned on
history carry over to the disjoint assessment items?

## Reproduce and audit

Run from the ranking checkout. The first command is the payload for a CPU job.
The second uses the promoted public files and two files from its output directory.
The third is an optional CPU payload for users with the verified archive.
The final command is synthetic only.

~~~sh
rank2/cpu.sh python3 -B -m rank2.finite_game run
python3 -B -m rank2.finite_game verify DIR/finite_game.json
rank2/cpu.sh python3 -B -m rank2.finite_game verify DIR/finite_game.json --rebuild
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m unittest -v rank2.test_finite_game
~~~

The run writes `finite_game.json` with bounds, witnesses, hashes and summaries,
and `finite_game.tables.json.gz` with exact aggregate menu means, both under
`RANK_PRIVATE`. Keep the latter private by default. Very small panels can disclose
information even through aggregates. The packed-table verifier needs no optimizer,
raw inputs or private group list. It verifies the game **conditional on those
tables**. Use `--rebuild` for the additional check of every menu mean against
the archive without the pack. The run automatically uses packed verification.

The input is fixed by the promoted `round_primary`, `identity_verified` and
`identity_assess` SHA-256 digests in the module. The reader checks historical
and assessment table hashes, the frozen historical top-16 sequence and the
judge roster. It compares prior float32 schedule means to guard alignment.
It never uses the rounded means for certification.

## What the intervals mean

The game allows every probability distribution $d$ on the 1,820 quartets
having each named pair present with probability $1/20$. One distribution
applies to the whole panel, independent of the item. Judges choose the highest
scalar score on each item and quartet, with ties going to the earliest of the
16 historical positions. Let $U$ contain their panel mean grades for each
quartet, $v(d)=d^\top U$. Each linked group has equal mass, divided equally
over its items. The target is

$$
R(U)=\min_{\pi\in\Delta_J}\ \max_{d,j}
          [v_j(d)-v(d)\pi].
$$

All reported bounds are in points, with 100 points per grade unit. The keys
under each panel's and summary's `metrics` have the following meanings.

* **history** and **assessment** enclose $R$ fitted separately to each empirical
  distribution. The latter allows hindsight on assessment, including adversarial
  search there. Only the roster and priority carry over from history.
* **history_bank** and **assessment_bank** enclose the two games restricted to
  the finite bank of layouts in the original historical search record. Each
  layout passes exact checks for all pair counts and five partition rounds.
  Either bank lower endpoint also lower-bounds the corresponding game over all
  legal five-round layouts. A general fractional law need not be such a layout.
* **transfer** uses the historical LP adversary's joint law over a recommendation
  and a schedule, frozen before evaluation on the assessment table. **match**
  uses the two original matched historical recommendations and equal schedule
  probabilities. For either joint law $Q$, with all utilities below evaluated on
  assessment, the **signed** gain and **oracle** gain are

$$
L=\mathbb E_Q v_j(d)-\max_c\mathbb E_Q v_c(d),\qquad
O=\mathbb E_Q\max_j v_j(d)-\max_c\mathbb E_Q v_c(d).
$$

  Then $O\ge\max(0,L)$ and $O\le R$ by comparing against any fixed mixture.
  The **recommendation** cost $O-L$ and **design** cost $R-O$ add to
  $R-L$. Thus a negative transferred gain can coexist with informative schedules.
  A nonunique history optimum can yield different transferred gains. On history
  the numerical search recommends the highest mean judge for each law. Exact
  probability repair leaves that recommendation in place.
* **stress** bounds the worst assessment regret of the historical game mixture
  $\pi_H$, with a new adversarial response fitted on assessment.
  **mixture_cost** subtracts the optimal assessment game value. This stress
  includes ordinary failure of historical judge choice to transfer. It can be
  positive even if $R=0$.

Summary intervals average panel endpoints with the original stratum weights.
The main summary assigns one third to each source, subdividing MIST equally
between OEG and XLSum, then uniformly by panel. Each panel has its own judges,
strategies and schedules. No shared adversary, sampling model or population
interval is implied. Counts classify panels from their outward endpoints.
The widths quantify numerical uncertainty alone. Small panels can have large
empirical game values from sampling variability.

## Why the certificates hold

The integer payoff routine uses the exact binary64 grades given by the reader.
It multiplies by a common dyadic denominator and the least common multiple
of the group sizes, then sums the selected numerators by bounded integer
digits to prevent overflow. This certifies mathematical equal-group weights
for the **represented** grades. It does not recover any decimal precision lost
before the reader.

For any candidate historical or assessment lower witness, normalize its
recommendation masses and each menu law as rationals. Repair pair exposures
using the right inverse and uniform shift in [game_audit.md](game_audit.md).
The verifier directly checks the resulting nonnegative integer masses against
all 120 pair totals before division by their sum. Oracle relabeling yields the
lower bound $O$. For a fixed strategy even one repaired law gives a valid
lower bound by direct evaluation.

For the matching upper witness, let $A$ be the pair by quartet indicator matrix.
For each comparator $j$ and **any** vector $y_j$ of 120 prices, its regret
against $\pi$ is at most

$$
\frac{\sum_e y_{je}}{20}
+\max_S\big[U_{Sj}-(U\pi)_S-(A^\top y_j)_S\big].
$$

This follows by averaging the bracket over any legal law. The residual can
have either sign. Maximize the bound over $j$. The finite-bank version simply
takes the maximum over its listed layouts. All comparisons after numerical
proposal are rational, with outward integer ticks of $10^{-12}$ point and
outward binary64 endpoints. A run stopped early by `run --limit 1` still
certifies intervals, potentially wide. The default limit is 40 iterations.
There is no inference about unseen panels or untried judges.
