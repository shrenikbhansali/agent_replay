# How far must a score move to change the winner?

Use an observed panel at **K = T**, one independent score table per judge. Each model may edit at most one slot per prompt. Preserve every existing score tie within a prompt, introduce no new tie, and preserve every indexed uniform-exposure pair total separately within source and pass count. Average the winning grade over all slots sharing the maximum. All other scores, grades, prompt weights, slot counts and candidate identities remain fixed.

**Recommended headline.** Report the smallest maximum edit, as a fraction of its own judge's original score range on that prompt, that makes a judge outside the original leaders a strict winner. Use only replacements already observed from that judge on the same role. Give the unrestricted-real lower limit and the result with an extra score-distribution constraint alongside it. Include how many edited slots witness the reversal. An edit to one cell can be numerically large, so a sparse count alone gives little information about sensitivity.

This audit certifies finite counterfactuals. It makes no assumption that score changes from retraining, noise or machine rounding are independently selectable. It gives no frequency or likelihood estimate for those events.

## Run

From the repository root, synthetic tests require no panel.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m unittest rank2.test_bounded_edit -v
~~~

The archive entry point requires the CPU job wrapper. It reads only the cached GSM and College Math panels for selection and deployment, analyzing each role separately. It does no model inference, regrading or data acquisition.

~~~bash
bash rank2/submit.sh bounded-edit 1 35 6G rank2/cpu.sh python3 -m rank2.bounded_edit gsm college_math
~~~

The new private job directory contains a report named TASK_ROLE_bounded.json and private endpoint witnesses in TASK_ROLE_bounded_proofs.json.gz. Keep the proof files private. Each entry contains a prompt index, slot index and replacement score in Python hexadecimal format. Each proof's digest uses compact JSON with no spaces. The report contains both the original and cached panel fingerprints.

## What to read

For example, front.observed_ratio.first_new gives the critical maximum movement for a new strict winner on observed output levels. Inspect its witness for the actual margin, number of edited scores, partial crossings on singleton-grade rows and displacement quantiles by judge. The new label means **outside the set of all baseline maximizers**. Ties among the original leaders alone do not count as a new winner.

| Report field | Interpretation |
| --- | --- |
| base, original_leaders | Full-list integrated grade averages and all initial maximizers |
| diagnostics | Per-judge binary precision checks, spreads, tie prevalence and unbalanced rows |
| minimum_flip_infima | Quantiles of the least local real displacement ratio that could change a grade on a movable row, before asking for compensating shifts |
| first_new | Smallest maximum cap for a new strict leader, allowing independent edits by judge |
| first_one_judge | The same question with only one judge changed, computed on range frontiers |
| first_all | Smallest cap making every judge individually attainable as unique winner, potentially in different worlds |
| caps | Fixed-cap endpoint table. A null cap in this table means unlimited |
| low, high | Exact attainable utility endpoints displayed as fractions of prompts, or feasible inner endpoints for swaps |
| edits_low, edits_high | Fewest edits attaining each exact endpoint. For swaps these are counts in the constructed witness |
| winners, new | Possible strict winners and the subset outside the baseline leaders |
| reversed_pairs | Pairs in descending baseline order that can be strictly reversed individually |
| max_new_margin | Best lead attainable by a new judge over its closest rival |
| first_sampled_witness | First tested range cap certifying a new leader using same-grade score exchanges |

A null onset in a computed exact frontier means the requested event is impossible even without the cap in that domain. A null swap witness means the construction did not certify it at the tested caps. The raw integer endpoints low_num and high_num use the common denominator in the report. The display fields cap and utility fractions are rounded floating-point renderings. The field exact stores the rational threshold, **squared** for sd2. A real-valued onset is open, so an arbitrarily small further increase suffices. A discrete onset is attained. This distinction can disappear in decimal rendering near a precision boundary.

A model can be made the strict winner precisely when its attainable maximum beats every other model's attainable minimum. Independence across judges allows these endpoints simultaneously. A first-new witness uses the high endpoint for the chosen judge and lowers only competitors that would otherwise prevent a strict win. Its edit count is feasible. Minimizing the total number of edits across all possible reversals is a separate optimization. The same prompt may be changed on distinct models in a multi-judge witness. Use first_one_judge if only one score table may change.

## Units and precision

All caps are pointwise. The cost of a multi-edit witness is the largest of its edit costs. The original panel defines all scales, with duplicate slots retaining their weights.

| Frontier | Allowed replacement and unit |
| --- | --- |
| real_ratio | Arbitrary finite real. Absolute movement divided by within-prompt range |
| grid_ratio | Closest legal finite value on a fitted binary grid. Same range unit |
| observed_ratio | A value in that judge's original score alphabet on this role. Same range unit |
| swap_ratio | Exchange two existing values within judge, source, pass count and grade. Same range unit |
| grid_sd2 | Binary grid, in within-prompt population standard deviations |
| grid_steps | Binary grid, in finite representable steps between old and new values |
| observed_cdf | Observed alphabet, absolute change in empirical midrank fraction among this judge's role-specific scores |

Range normalization is invariant to positive affine transformations, has a clear unit on each prompt and needs no arbitrary floor. A zero-range row is frozen. Outliers can make a sizeable change look small in these units. Standard deviations provide a complementary scale. The empirical midrank changes are invariant under every strictly increasing transformation. They compare movements in dense score regions with ones in the tails. The target need not stay within its original prompt range, even if it comes from the observed model alphabet.

The grid is the first of bf16, IEEE binary16, binary32 and binary64 containing **every cached value exactly** for this judge and role. The first two formats have different exponent ranges. The preference for bf16 when both fit is explicit. Representability counts appear in diagnostics. This is an empirical output-grid model. It cannot infer the actual production kernel, score transformation, decimal rounding or treatment of subnormals from stored numbers. In particular an archive tag mentioning bf16 need not imply bf16-valued scores. Both signs of zero count as one level. The grid includes subnormals. A one-step test asks if an adjacent encoded value can suffice. A long path through zero can count many steps despite a moderate absolute change. For that reason observed output levels and the range frontier are more informative primary units. The grid is a precision sensitivity check.

## Sharp one-slot reduction

Write P and N for the two grade counts. Only singleton score blocks are eligible because changing one member of a tie would break it. This freezes same-text duplicates in the cached table. Holding all other prompts fixed, any difference between two pair files must keep the same total. Their differences are assumed to span the rectangle contrasts within each prompt, as in the indexed experiment. The changed pair-credit matrix has just one affected row or column.

* With another candidate of the edited grade present, every opposite comparison must change by the same amount. A nonzero edit affecting the outcome crosses **every** opposite slot. For an upward crossing from x the absolute real displacement must exceed \(\max s_{\rm opp}-x\). For a downward crossing it must exceed \(x-\min s_{\rm opp}\). Both strictly exceed the opposite-grade score span for a permissible full crossing.
* With a singleton grade the comparison frequencies are forced. Partial crossings are allowed. Enumerate each open gap between opposite score levels, including both tails. A block of tied opponents crosses together.
* A zero-crossing edit can never affect the winning grade. Homogeneous prompts are constant too.

These open intervals are exhaustive. Every point of a given interval has the same shifted grid count and winning grade. For the two discrete domains, enter the interval from the original score, skipping occupied values, and keep the closest feasible point. Distance, step count and empirical midrank movement are monotone along that path. For reals, keep the excluded boundary as an infimum and apply a strict inequality at fixed caps. The finite set of other scores excludes only finitely many interior choices. Every selected open interval can be realized simultaneously at any cap strictly above the reported infimum.

Let d be the signed change in full-grid wins. No tie status changes, so d is integral. Every indexed file of L comparisons on that row with equal exposure within grade shifts by \(Ld/(PN)\). For a singleton this follows from the forced frequencies, and otherwise from crossing a whole row or column. Consequently the exact constraints are zero sums of d within each source and pass count at fixed T and common L within that stratum. They also preserve every indexed pooled file and every equal-row mean. Preserving all of these finer strata is stronger than preserving only one coarse aggregate. The lower limits apply to the stated constraints. They are not impossibility results for the coarser experiment alone.

At a given cap, run a multiple-choice dynamic program for each stratum. For each prompt choose an admissible crossing or leave it unchanged. At each total shift keep the minimum and maximum integrated utility gains, breaking endpoint ties by fewer edits. The final shift must be zero. Utilities are integers after scaling by the least common multiple of 1 through T. The code divides by the common gain factor and uses a lexicographic integer objective. It uses int64 only when a worst-case bound is safe, with a Python-integer fallback. Suffix shift ranges prune unreachable states. Scores are treated as exact dyadic rationals when pricing edits and comparing breakpoints. All endpoint tests and winner comparisons use integers.

The feasible set grows monotonically with the cap and can change only at a row-action price. Binary search over these exact prices finds the first achievable event. The stored predecessor and successor winner sets document the crossing. The discrete first-new and first-one-judge witnesses are backtracked and checked directly against the raw comparisons, top ties, displacement costs and stratum balances. The report verifies the nesting of all four range frontiers at each tabulated cap.

## A stronger feasibility check with exact score histograms

The swap construction exchanges a score on one prompt with a score of the **same grade** on another. Both scores must cross every opposite slot, and the prompts must have the same source and grade counts. Opposite shifts then cancel. Each row keeps its complete tie partition. This preserves the entire empirical distribution of scores separately by judge, role, source, grade count and grade, even for downstream summaries such as grade-conditional means and calibration bins. Prompt-specific score relationships can still change.

For each direction construct the graph of profitable feasible swaps and greedily take disjoint edges in descending utility gain, with cheaper swaps breaking ties. Each chosen edge can block at most two optimal matching edges, each of no greater weight. Hence the achieved endpoint movement is at least half the best in this disjoint full-crossing swap class at that cap. Keeping a better witness from a smaller cap only improves the guarantee. This is an inner feasibility test. It does not claim optimality among all permutations of scores or even all feasible swaps on singleton-grade prompts.

## Synthetic checks

The tests exhaust binary labels, ternary score vectors and candidate gap probes on lists through four slots. They compare the one-edit characterization with direct rectangle checks, compare both dynamic programs with explicit enumeration, exercise partial singleton crossings and verify precision boundaries, ties, stratum restrictions and the monotone-invariant midrank unit. A two-prompt example has a real open onset at \(3/4\), a binary-grid onset at \(3/4+2^{-135}\) and an observed-alphabet onset at one. Preserving the grade-specific score histograms by swaps certifies a reversal at \(4/3\). These are synthetic examples only.
