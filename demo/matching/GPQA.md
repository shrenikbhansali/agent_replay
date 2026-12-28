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
