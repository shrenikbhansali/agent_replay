# Can every reward model lead by five points, yet the original winner almost never lose at random?

This is a stand-alone audit of the GPQA **pair-accuracy** subtest in Preference Proxy Evaluations. The unit is a question–generator row, with five displayed correct–incorrect comparisons. The original scores and released comparison choices are public. We calculate two properties of the very same alternatives. We impose no assumptions about how the released choices were sampled.

## Run the two checks

Use Python 3.10 or later with NumPy. The witness **search** also needs SciPy with `scipy.optimize.milp`. Tested versions include NumPy 1.24.3 and SciPy 1.10.1. Run from this directory, without the Python optimization flag. No GPU, model inference or project checkout is needed. The witness files stay in your own temporary directory.

~~~bash
store=$(mktemp -d)
python3 find_gpqa.py "$store" "$store/witnesses.npz" --download
python3 audit_gpqa.py "$store" --certificate "$store/witnesses.npz"
~~~

The first command retrieves about 160 MiB from the public PPE release, checks both SHA-256 digests, reads the source comparisons, compares two independent enumerations and runs 13 integer feasibility searches. A timeout is inconclusive. Increase `--seconds` above 120 to allow more time per search. The exact witness can vary. Only the verifier determines whether it is correct.

The second command needs only `ppe.py`, `audit_gpqa.py`, NumPy, the source files and your witness. It runs without SciPy. Both entry points validate the pinned inputs. For an offline run put [data.zip](https://huggingface.co/datasets/lmarena-ai/ppe-result-data/resolve/e12638f5e3751057068947cae94afa75a6511cbe/data.zip) and [results.json](https://huggingface.co/spaces/lmarena-ai/preference-proxy-evaluations/resolve/ebb58d8d8e5927d6ca61e5a381d8ba8d9dcef9a8/results.json) in the temporary directory, rename the second file `board.json` and omit `--download`. Use a fresh directory if switching versions. The sources and hashes are in `ppe.SOURCES`. See the [original metric](https://github.com/lmarena/PPE/blob/d10a92f851655d2176a1a7bf2ac7d0ca70746ccd/utils/scorers.py). A score tie gives the decision to the displayed right answer.

To check the random comparison and sharp **upper** bound alone, skip the search and run `python3 audit_gpqa.py "$store" --download`. Add `--trace` to print the 512 maximizing contributions locally. Add `--summary path.json` to write a new aggregate result file.

## Expected findings

- **Support.** The original 512 rows give 2,560 comparisons. Each of the 9,550 local choices belongs to one row. Reassign the incorrect answers within side, holding every correct occurrence fixed and keeping the original histogram of exact pair multiplicities. Collapse duplicate assignments that differ only in labeling repeated occurrences. There are 13 reward models after excluding the verbosity control. The two enumerators must agree on every alternative and score.
- **Attainment.** For each requested leader the other twelve tie 139 decisions behind. Each has 11 available one-unit switches on separate rows, possibly with a common offset to all scores. Give the runner-up 11 switches, third place 10, continuing to zero for last. This covers 13! = 6,227,020,800 strict orders with at least 128/2,560 between first and second. The verifier checks the 13 constructions without iterating over billions of orders.
- **Optimality.** Request Eurus 7B first and Athene 70B last. Summing their largest legal row gaps gives 139 decisions. The runner-up needs at least 11 decisions over last, so the universal guarantee is exactly 128 decisions, or five percentage points.
- **Uniform comparison.** Independently draw a legal vector uniformly in each row. Convolution of integer counts gives about 1.4084352 × 10⁻⁶ for the runner-up strictly beating the leader. Summing the twelve strict reversal probabilities bounds the chance that *any* rival beats the leader by 1.5130208 × 10⁻⁶. The verifier distinguishes loss from tie and prints an outward-rounded bracket. No independence across rivals is used.
- **Failure tests.** The verifier deliberately swaps opponents across sides, assigns one row twice and mislabels the beneficiary of a switch. Each corrupted construction must be rejected for the specified reason.

This package audits the two public GPQA claims about scalar reward models. Scores computed for joint language-model judges have different inputs and numerical conventions. They require a separate reconstruction. The supplied source files contain no model responses, individual scores, pair assignments or model weights.

## Check 2,880 six-judge score vectors

The six judges choose between two displayed responses. GPQA and IFEval each have 512 rows of five comparisons. One judge earns 0, 1 or 2 units per orientation. The denominator is 10,240. Keep all thirteen scalar totals fixed. For each strict ordering we separately protect the winner's lead (`lead`) or each neighboring gap (`all`).

~~~bash
python3 audit_joint.py --negative
python3 audit_joint.py --negative --cache "$store"
~~~

The first command needs only NumPy and the extracted files. It checks 720 orders per task and goal. For each, reconstruct the scores, adjacent gaps and edit counts by summing eight groups of 64 rows. Check that each reference total matches exactly. Check the integer upper bound in the limiting order from the eight grouped sums of row maxima. The five nonnegative weights multiply the adjacent gaps. Thirteen signed weights multiply the reference changes. For `lead` subtract the weights of the last four gaps, whose required sizes are one, before dividing by the first weight and rounding down. For `all` divide by the sum of all five weights. The result must equal the smallest achieved margin. Every submitted group must also respect both dual inequalities. Six negative tests per task damage the score, calibration, permutation coverage, maximum, multiplier and edit record.

The second command also reconstructs all original reference totals from the pinned public data. It requires the files in the directory created above. Both commands **assume** the group counts and sums of maxima. A maliciously invented but internally consistent aggregate can pass. Neither check independently measures the individual judge decisions or proves that the row assignments exist.

### Full row checks on privately computed inputs

Grid files `gpqa.npy` and `ifeval.npy` have shape (512,5,5,2,6), with values 0, 0.5 or 1. In archive order, cross each correct occurrence with each incorrect occurrence. Score correct-left then correct-right. Judge order ABCDEF is OLMo 3 7B, Qwen3-8B, Qwen3-14B, Mistral Small 24B, Granite 3.3 8B and OLMo 3.1 32B. See the manuscript for the exact prompt, scoring rule, model revisions and numerical sensitivity. These grids require new model inference. The bundle omits private choices, generated text, grids and weights.

With those two grids, seek fresh integer assignments for the limiting orders using SciPy. These commands assume a directory `grids` with the two arrays and the public cache from above.

~~~bash
python3 find_joint.py gpqa lead "$store" grids/gpqa.npy
python3 find_joint.py ifeval all "$store" grids/ifeval.npy
~~~

Choose any order with `--order ABCDEF`. Use `--shard 0 1` for all 720 or, for example, `--shard 2 6` for one sixth. Use fresh output filenames for `--report`. Recalculate all terms on the supplied grids. The integer multipliers may prune choices but cannot make an infeasible test pass. Each success requires exact integer scores. A smaller recomputed upper bound can exclude a requested margin on the supplied grid. Timeouts and unsuccessful solver searches are inconclusive. Different hardware or instructions can change the grid and thereby the correct answer.

With the **original** choices available locally, `audit_joint.py --cache "$store" --grids grids --selections path/to/local/choices` additionally reconstructs every assignment and every limiting row maximum. The optional input consists of six archives named `TASK_RULE_MARGIN_6_INDEX.npz` per task and goal with integer keys for the zero-based lexicographic permutation number. Values are length-512 integer vectors indexing the sorted legal opponent lists. The complete pass requires the exact private fingerprints. Use `find_joint.py` for independent reconstruction without those files.
