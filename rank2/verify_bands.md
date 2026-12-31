# Independent audit of sparse ranking certificates

Run from the repository root. Source verification needs the fixed local panels, their fingerprints, public band summaries and private cuts. Standalone replay and synthetic tests use Python 3.10+ with only its standard library. Neither verification path calls the witness search, a solver, or the utility code.

~~~bash
python3 -B -m unittest rank2.test_verify_bands
bash rank2/submit.sh verify-gsm 1 10 4G rank2/cpu.sh python3 -m rank2.verify_bands \
  --task gsm --directory .bench/rank2/8140444 --pack
~~~

To regenerate cuts after reproducing the public-input panels, run the first command below and wait for completion. Replace JOBID with the returned job number. Substitute gsm and a distinct job tag for the GSM version.

~~~bash
bash rank2/submit.sh bands-college 1 20 6G rank2/cpu.sh python3 -m rank2.bands college_math
bash rank2/submit.sh verify-college 1 10 4G rank2/cpu.sh python3 -m rank2.verify_bands \
  --task college_math --directory .bench/rank2/JOBID --pack
~~~

The CPU wrapper sets RANK_PRIVATE to the new job directory. By default source verification checks both roles and saves one *_verified.json report per role there. Use --part selection or --part deployment to restrict the role. Outside the wrapper use --out DIR to save files. Omit --pack to skip writing witnesses. An empty public configuration makes no claim about feasibility. Check the number of verified certificates and the public digest against the intended release.

## What is proved

For each successful objective and each of J ordered bands, the verifier checks an independent construction for **every** model. It validates the original panel fingerprint, uses the text-cached panel for all computations, checks every indexed cuts digest and validates sparse row indices. Equal scores form one block including repeated texts. Within a row, a cut after c descending slots must end a whole block. Demoting the prefix below every original score or promoting the suffix above every original score preserves all ties. Choosing the smaller side changes exactly min(c,T−c) slots. This construction assumes arbitrary real scalar scores. It certifies possible orders without claiming a minimum edit count or requiring that a particular parametric model produce them.

For a changed row form the matrix D of changes in doubled credits between passing and failing slots. The values before differencing are 2 for a win, 1 for a tie, 0 for a loss. Grouping slots in the same score block gives identical matrix entries with known multiplicities. The verifier directly checks

\[
D_{ij}-D_{i1}-D_{1j}+D_{11}=0
\]

for all pass and fail blocks. Thus D is a row effect plus a column effect. Under any comparison file with uniform exposure on each side, mean pair credit changes by \(\sum D/(2P(T-P))\) on a mixed row with P passes. The sum counts slot multiplicities. It vanishes after pooling within each source stratum and pass count, as checked separately for every band and model. Homogeneous rows remain unchanged. This certifies all indexed files with those margins for equal-row means, or totals with the same number of comparisons per row within each group. Individual pair bits and row-level totals can change.

The verifier counts uniform size-k subsets without replacement. For a prospective highest selected block containing p passes and f failures, let z be the number of strictly lower slots. Its contribution to the expected grade is

\[
\binom{T}{k}^{-1}
\sum_{\substack{i\ge1,\,h\ge0\\i+h\le k}}
\binom p i\binom f h\binom z{k-i-h}\frac{i}{i+h}.
\]

Here i and h count the selected passes and failures in that block. Choosing uniformly among the selected top ties gives the final factor. We scale by the least common multiple of 1 through T and verify utility numerators and strict band separation with integers. The common denominator d includes the number n of rows. Only the two public display ratios use floating division, checked after exact separation.

Every permutation is realized by assigning its models bijectively to these bands. This uses independent edits across models. The public max_cells and max_rows bound one model at a time. In the audit report, total_cells and total_model_rows are separate worst-case sums across an entire ranking, computed by subset dynamic programming over assignments. A prompt edited for two models counts twice in total_model_rows. The report's min_gap_num and lead_num over d are the exact worst adjacent and top gaps among rankings assembled from these witnesses. Each adjacent pair must use distinct models and any such pair extends to a permutation. The public bounds may be smaller because band extrema can use the same model.

## Compact optional replay

~~~bash
python3 -B -m rank2.verify_bands --replay .bench/rank2/VERIFY_JOBID/gsm_selection_witness.json.gz
~~~

The gzip file contains a versioned JSON object. For each anonymous stratum and pass count, it stores independently grouped histograms for the models in a common anonymous order. A histogram entry records a list of descending tie blocks [passes, failures], the number of identical rows, and actions [claim, band, cut, count]. Claims enumerate nonempty objectives by sorted configuration key and then sorted objective name. For a fixed model and band, each action consumes copies from its histogram entry. Bounds on these counts ensure a realization on distinct rows. Across different models the row assignments can be independent since each operation changes only that model's scores. Group sizes and pass counts must agree across models.

The pack omits prompts, texts, scores, source row indices, stratum names, model names and original cuts hashes. It retains weak orders of grades, counts and aggregated edits. Rare patterns could be linked to external data. Treat the pack as a derived data product subject to release review. Replay proves arithmetic and realizability on the supplied histograms. Source verification additionally binds the histograms to the raw fingerprint and indexed cuts. To link a replay with that check, compare pack_sha256 to a trusted source verification report. Digests use UTF-8 JSON with sorted keys, no whitespace and Python's default ASCII escaping, before compression. The report also binds the full public summaries via public_sha256. A matching digest establishes file consistency only when compared against a trusted reference.

## Fixed GSM check

On job 8140444 the source-to-pack checks and in-memory gzip replay passed for 10 certificates on each role, each covering 720 orders on 320 rows of width 32. The compressed witnesses occupied about 43 kB per role. No private witness files were exported during this check.

| Role | Canonical pack SHA-256 |
| --- | --- |
| selection | fd9d3d533cbdbee0ef0bb0969933caeae8b3a48a0999dce1bc739e55b43ffa86 |
| deployment | 95b3a5f4843b3fcf66ba845c6f64107f16b5664c411d38b1053fc3e7ed370f58 |

Tests exhaust binary grades and ternary scores for four slots at every budget, compare against explicit subsets and slot comparisons, and check assignment costs. Negative cases include malformed or rehashed edits, split ties, cache errors, stratum leakage, reused copies, false summaries and overlapping bands.
