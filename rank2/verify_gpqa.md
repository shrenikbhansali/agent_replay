# Check all 6,227,020,800 GPQA rankings without a solver

The [checker](verify_gpqa.py) proves that a common test can realize **any strict order of the 13 scalar reward models** with a first-place lead of 128 correct decisions out of 2,560, exactly five percentage points. It proves that no larger lead can be guaranteed for *every* order. This is a score-aware existence result on the GPQA pair-accuracy subtest of Preference Proxy Evaluations (PPE).

## Run the proof

Use Python 3.10 or later. The standard library suffices. Copy the checker and the [32,862-byte certificate](evidence/gpqa_certificate.json) with its evidence directory, or run from the checkout.

~~~bash
cd rank2
store=$(mktemp -d)
python3 verify_gpqa.py "$store" --download
python3 verify_gpqa.py "$store" --order 12 0 8 9 10 7 4 1 3 5 6 11 2
GPQA_STORE="$store" python3 test_verify_gpqa.py
~~~

For offline use, supply a directory containing [data.zip](https://huggingface.co/datasets/lmarena-ai/ppe-result-data/resolve/e12638f5e3751057068947cae94afa75a6511cbe/data.zip) and [results.json saved as board.json](https://huggingface.co/spaces/lmarena-ai/preference-proxy-evaluations/resolve/ebb58d8d8e5927d6ca61e5a381d8ba8d9dcef9a8/results.json) and omit `--download`. Both paths check SHA-256 pins before parsing. No member of the ZIP is extracted or executed. Keep the source files private. Use `--certificate FILE` to supply a different path.

The optional order is first to last, with zero-based indices in lexicographic order of the scalar-model filenames in the board's `gpqa_best_of_k` entry, excluding NaiveVerbosityModel. For every run, the checker instantiates a cyclic example for each possible leader and recomputes every adjacent gap. With `--order` it also instantiates the requested ranking and checks its gaps. Output is an aggregate JSON summary.

## Why the ordinal certificate works

1. **Reconstruct the legal choices.** Each of 512 question–generator rows has five comparisons. Fix each correct slot in its displayed position. Permute the incorrect slots separately by side. Preserve the histogram of multiplicities of exact slot pairs, counting repetitions independently of display order. Collapse repeated assignments of identical slot indices. The total across rows is 9,550 legal choices. A slot remains distinct when its text happens to repeat elsewhere.
2. **Recompute the joint credits.** Each legal choice yields a single vector of 13 integer counts, each between zero and five. All models see the same choice. Following the [PPE scorer](https://github.com/lmarena/PPE/blob/d10a92f851655d2176a1a7bf2ac7d0ca70746ccd/utils/scorers.py), replace error entries by the corresponding model file's minimum valid scalar, and give ties to the right-hand response. Recompute and check every released scalar accuracy. Sort and deduplicate the credit vectors separately within each row. This leaves 5,769 vectors summed over rows. Equivalent choices have identical consequences for existence. Their multiplicity would matter for probabilities.
3. **Read only ordinals.** Sort the rows lexicographically by their entire sorted credit supports. Rows with identical supports are interchangeable. Each of 13 records contains one base ordinal per row and one optional alternative ordinal per row (−1 means absent). Both index the row's distinct joint credit vectors, starting at zero. The certificate carries no prompts, answers, source identifiers, opponent assignments, individual scores or model decisions. A reader with the public archive can recompute a representative assignment for each selected vector. This is data minimization, with no claim of secrecy against a holder of the public inputs.
4. **Establish attainment.** On each base the designated leader is 139 decisions ahead of all twelve tied rivals. The checker infers the beneficiary of each switch by subtraction. It requires a single unit gain for that model relative to all others, allowing an equal offset to every model. Every common offset in the supplied witness is zero. Each rival has exactly 11 switches, with 132 distinct switch rows per leader. For any requested tail order, give the runner-up 11 switches, the next model 10, and so on down to zero. Disjoint rows allow simultaneous activation. This realizes 13 × 12! orders with a lead of 139 − 11 = 128 and all remaining adjacent gaps equal to one.
5. **Establish optimality.** For each ordered pair, sum its largest feasible credit difference per row. The smallest of these 156 sums is 139. Put that pair first and last. The runner-up must lead last place by at least 11 integer decisions. The top gap for that order cannot exceed 128.

The result leaves the frequency of a switch under any sampling law open. See the [separate probability audit](../demo/matching/GPQA.md) for the independent uniform reassignment law on the original legal choices. The proof concerns the fixed 13-model panel and the original tie rule.

## Provenance and failure tests

The certificate encodes a fresh search on the pinned release. It preserves the joint credits for all 13 bases and all 1,716 switch alternatives. See the [separate reconstruction summary](evidence/gpqa_replay.json). The certificate including its final newline has SHA-256 `72cf86bc2290cfbda0cfa6955d1ce0988fc90212295e9c72e1e649dcff42261f`. The [tests](test_verify_gpqa.py) verify this identity independently of the arithmetic proof, exercise malformed ordinals, bad source hashes, lost or misallocated switches, wrong gaps and a false sharpness claim. With GPQA_STORE set they also reject a damaged copy of the real certificate after public reconstruction.

To convert an independently searched local witness, use the optional command below. This one conversion requires NumPy. The input stays private. Do not expect a new search to reproduce identical choices.

~~~bash
python3 verify_gpqa.py "$store" --encode "$store/witnesses.npz" --certificate "$store/new.json"
python3 verify_gpqa.py "$store" --certificate "$store/new.json"
~~~
