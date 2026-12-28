# How to audit one test file

This package checks a proposed randomization procedure on finite tables of options. The probability model is a uniform random local option on each question–generator row, drawn independently across rows. Each option supplies a vector of integer scores shared by all models. Options can repeat a score vector. Never deduplicate two otherwise distinct legal assignments just because the models agree on their scores. The checks condition on all scores and all available options. They say nothing about population accuracy.

## Apply the check to your own data

Use Python 3.10+ with assertions on. This command uses only the standard library.

~~~bash
python3 design_check.py --file example.json
~~~

Replace `example.json` with an object of the same form. Each row has a zero-based `chosen` option index and `scores`, an array of options by models. The columns follow `names`. Use integer credits on one common scale. Sum scores across rows. Scale half credits to integers, for instance by doubling all scores. The user defines and verifies the alternatives. This tool does not check the underlying assignment rules or enforce that your generator really used uniform independent draws.

~~~json
{
  "names": ["R", "S"],
  "rows": [
    {"chosen": 0, "scores": [[2,1],[1,2]]},
    {"chosen": 1, "scores": [[2,1],[1,2]]},
    {"chosen": 0, "scores": [[2,1],[1,2]]}
  ]
}
~~~

The two models have the same expected total of 4.5. Both can win. Under independent draws each wins with probability one half. A different procedure drawing uniformly from 001, 010, 100, 111 gives R three wins in four while keeping every row fair. Drawing the complements favors S. Each string is one file. The two constructions are different distributions.

### What the output means

* `mean` is exact. Rank by this value when your goal is the average over all legal assignments. `first_by_mean` breaks any tie by input order. The flagging rule never depends on that choice.
* `lo` and `hi` are the smallest and largest attainable totals with **both** inclusive tail probabilities above `alpha/(2M)`. The default `alpha` is 0.05 and M is the number of models. The probability of flagging any model under the announced law is at most alpha by a union bound, even though everyone sees the same file. Specify `--comparisons N` before analysis to include more model totals in the family. Use `--alpha 0.01` for a different target. The integer fields ending in `_ceiling_1e12` are probabilities rounded up in trillionths.
* `passing_gap_lower` subtracts the largest rival's upper endpoint from the mean leader's lower endpoint. A positive gap guarantees a strict winner on **every** passing file, with no assumption on how it was made. A nonpositive gap is inconclusive. `strict_overtake` and `loss_of_strict_first` are union bounds under independent draws. The latter counts ties for first as failures. Use `--skip-paired` to omit them.
* Predeclare the support, roster, statistic and multiplicity family. Keep the full results even after a flag. Verify the procedure and publish the record of draws. Discarding flagged draws would itself change the law. A rare outcome is possible under correct implementation, and an ordinary-looking total cannot establish independence. These fixed-table probability bands are not confidence intervals for a population. The cost depends on the range of integer totals. Very large scales can make convolution expensive.

## Check the manuscript

The remaining programs use NumPy 1.24+ and no GPU or optimization software. First check `sha256sum -c SHA256SUMS`. Work on the original archive in a fresh directory. These commands use the included anonymous integer option scores.

~~~bash
python3 -m unittest test_design test_majority
python3 design_check.py --panel original_gpqa
python3 single_switch.py original_gpqa --jobs 4
python3 ifeval_corner.py
python3 verify_majority.py --save majority.json
python3 file_audit.py --jobs 4 --save audit.json
python3 check_panels.py audit.json --jobs 4 --save applied.json
~~~

The first full panel gives Athene 70B a band of 1,498–1,546 and InternLM2 20B a band of 1,439–1,493. No rival has a higher upper endpoint. Passing therefore implies a lead of at least five decisions. Per-task 5% checks with a separate family for each roster give disjoint leader bands in nine out of ten main panels. With a single family of 95 model totals this becomes eight out of ten. All ten observed files are inside the respective bands. This is an illustration of the procedure. There is no assumption about which procedure the actual evaluator used.

The audit of the shared coin should recover a first-place probability between 0.650057000017338 and 0.650057000017428. The independent probability is between 0.000001406194730 and 0.000001408435208. In both cases a tie counts as failure. `file_audit.py` also reports every rival's conditional failure probability, and two additional panels that reuse the original assignment law under changed scores. `check_panels.py` checks the generic file test against a separate implementation. Across the ten original panels the sum of independent upper bounds on losing strict first is at most 0.025348746468. It requires only row independence within each panel, even if the panels share draws.

For the full scope of the coin results run the following. Use fewer workers if needed.

~~~bash
for family in original joint
do
    keys=""
    for task in gpqa ifeval math mbpp_plus mmlu_pro
    do
        keys="$keys ${family}_${task}"
    done
    python3 single_switch.py --save first --jobs 4 $keys
    python3 coin_scope.py --save more --first first --jobs 4 $keys
done
~~~

`single_switch.py` uses one task-wide high branch with probability two thirds in the primary test. It ranks options by the target's own performance, the negative of the incumbent's performance or the gap respectively. Equal-score alternatives are exchangeable at the cutoff. The program also evaluates five other branch probabilities on GPQA and IFEval. `coin_scope.py` uses the first rule on every model, then checks the frozen rule on two other sets of GPQA scores. It studies alternative information sources, including single positions, on GPQA. Bounds use exact integer probability convolutions separately on each branch, with the largest individual loss probability and the sum of loss probabilities bounding the probability of any loss. Round probability bounds outwards. Very small positive endpoints can display as zero on the lower side.

### Independent calculation from the public records

Fetch `data.zip` from the [PPE release](https://huggingface.co/datasets/lmarena-ai/ppe-result-data/resolve/e12638f5e3751057068947cae94afa75a6511cbe/data.zip) and save the [published results](https://huggingface.co/spaces/lmarena-ai/preference-proxy-evaluations/resolve/ebb58d8d8e5927d6ca61e5a381d8ba8d9dcef9a8/results.json) as `board.json` in the same private directory. The pins match the `winners.zip` package, whose download command can also populate that folder. Run the following with the path to that directory.

~~~bash
python3 public_gpqa.py /path/to/public-inputs --verify-panel original_gpqa.npz
~~~

This explicitly checks hashes and rederives all scores from the original records. It imports neither the other public parser nor the probability program. Its only project import is `second_probability.py`, a second implementation of both branches and the probability bounds. No benchmark text or archive member is extracted. Scores marked `$ERROR$` get that model's minimum finite task score. On GPQA these markers affect four incorrect slots of Nemotron, all at zero-based slot 31 on rows 193, 283, 341 and 413 in lexicographic order of the original keys. Only row 341 uses one in the legal comparison set. Tied scalar scores choose the right-hand occurrence. The result is conditional on this scoring convention.

## Reading the majority certificates

`verify_majority.py` verifies 78 majority witnesses and 141 exclusion proofs across 21 panels, with 414,258 full files in the positive parts. This tests existence separately for each target, with arbitrary dependence among the rows. It reuses the deterministic quota decoder, then checks every expanded file, all rival margins and every row's capacity. It independently verifies the numerical and instruction transfers, including the residual masses. Use `--skip-transfer` for a faster pass.

For each impossible majority, a nonnegative combination of rival gaps admits an upper bound of at most one half. Each claimed sharp champion probability has a separate equality certificate in `winners.zip`. On IFEval, `ifeval_corner.py` exhibits a distinct head-to-head law for each rival of Athene 8B and verifies the impossibility of a majority against all of them at once. A simpler upper-half test in `verify_majority.py` works against the released leader for 140 of 141 exclusions. A model that passes that test can still fail the comparison with several opponents.

### File format and provenance

`panels.json` lists model order, denominators, original and expected total credits, and the hashes of the 23 integer files. There are 21 primary or sensitivity cases and two repeats. The files contain row lengths (`sizes`), the flattened matrix of integer option totals (`options`), local released choices (`index`, or −1 for the RM-Bench hypothetical reductions), and one flattened vector of winning-file usage counts per positive model. The latter are keyed by decimal column number. `positions.npz` only decomposes the two GPQA runners-up's option totals into their five component credits. Loading requires no pickle. These inputs allow checking inferences conditional on the recorded credits. Only the public scalar PPE panel has a full independent raw-input path here. Repeating model inference is a separate experiment.

* `original` uses 13 common scalar reward models on PPE. `half` changes tied scores to half credit. `clean` holds flagged rows at their original comparisons. `expanded` adds three Skywork models in the order `sl`, `sq` and `sn` specified in the manuscript.
* `joint` uses OLMo 3 7B, Qwen3 8B, Qwen3 14B, Mistral Small 24B, Granite 3.3 8B and OLMo 3.1 32B in that order. Scores average both orientations and grant half credit on ties. `repeat` changes the numerical implementation, `instruction` changes the instructions.
* The two hypothetical reductions of RM-Bench (`rmb_all` and `rmb_balanced`) use six matchings of styles and three difficulty-preserving matchings, respectively. The full nine-cell benchmark has no such choice. `scalar_rmb` uses the three extra Skywork models.
* Code is provided for review and checking claims. The package contains derived numeric measurements, no prompts, responses or model weights. Upstream public evaluations and model weights retain their own terms.

## First place, limited independence and rounding

The following uses the same numeric arrays as the checks above. Start in the unpacked directory with Python 3.10+ and NumPy 1.24+. Set `--jobs 1` on a small CPU, or omit that flag. The last command alone needs SciPy. Run Python with assertions enabled.

~~~bash
python3 -m unittest test_limited
python3 file_rates.py . --jobs 4 --save distributions.json
python3 limited_run.py . --jobs 4 --save limited.json
python3 round_run.py . --jobs 4 --save rounded.json
python3 -m unittest test_rounding
~~~

* `file_rates.py` computes unconditional and branch-specific pairwise gap distributions for the opening figure from integer coefficients. The ten main panels get a lower and upper bound on strict first under row independence. In `original_gpqa` the `sharper` entry uses six positive combinations of two rival gaps for a stronger lower bound. The discrete distributions saved for plotting drop outer terms which round to zero at 16 decimal places. We compute every tail and mean before this export.
* `limited_run.py` bounds the risk of losing first place when the choices on every set of up to `t` rows are independent. Each column is indexed by `orders`. Divide bounds by `scale`. The `weak_any` event includes ties, `strict_any` does not. The program also convolves under full independence on the main GPQA panel and checks every moment against that direct computation. Polynomial bounds give sufficient conditions. A large upper bound is inconclusive.
* `round_run.py` checks how often the ordered and symmetric sufficient conditions certify file laws, with separate exact recomputation of the masses used in a positive certificate. A zero lower bound here says that a particular search failed. Use the separately decoded witnesses for the complete finite majority classification. The small additional tests with SciPy enumerate joint files for random problems and compare against linear programs, without relying on numerical LP output to certify any empirical result.
* For an example of generating and replaying independent choices on every four rows, try the code below. Rows need not have the same number of options. Freeze all option indices and the draw protocol before looking at scores. Draw once. A transcript alone cannot show whether someone selected the coefficients.

~~~python
from limited_draw import sample

sizes = [4, 3, 7, 12, 6, 6, 3, 4, 120]
choices, transcript = sample(sizes, 4)
assert sample(sizes, 4, replay=transcript) == (choices, transcript)
~~~

The CPU experiments on the PPE tables above do not require or use the optional multiple-choice adapters. All numerical scores refer to the exact finite tables included here. No external downloads are needed unless independently reconstructing the public model records.
