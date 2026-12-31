# Supplementary deployment grading sensitivity

The [fixed tournament](../prereg/rank2_decision_v1.md) uses the released labels. This supplement asks how its *deployment* comparison changes under an independently implemented, selective numeric grader. Question membership, RM scores, budgets, selector decisions, tie rules and deployment weights stay fixed. Both graders use the same archive answer keys. Agreement cannot establish the correctness of a key or the validity of a solution.

The parser was designed after checking release documentation, schemas and formatting in pilot examples. Its precision has no human validation. This is an exploratory diagnostic. Freeze the implementation before reading held-out diagnostics and report both panels, including any low coverage. The [source audit](grading_audit.md) gives links, provenance, release caveats and reasons for excluding RewardBench 2 from this check.

## Inputs and reproducibility

* **GSM8K** uses the 32 Qwen2.5-1.5B slots numbered 0 to 31. Join candidate `text` to the `gold` reference in `data/items.jsonl` by question ID, requiring `gsm8k-test` and `numeric`. The candidate field `answer_key` groups predictions and is never a reference.
* **College Math** uses the 64 archived `code` strings in their original order, joined by `idx` to `gt`. Neither `pred` nor the identity of the generator enters the parsing rule.
* The loader checks file hashes in the [quantized-verifiers](evidence/quant_inputs.json) and [AceMath](evidence/ace_inputs.json) manifests. It uses the ordered, fingerprinted cohort, then checks panel hashes, original flags, UTF-8 lengths and first occurrences of identical texts. Any mismatch aborts. Label comparisons occur after the parser receives only reference and response strings. The frozen panel and its files remain read-only.

Run the synthetic suite from the repository root. The two integration tests require PyArrow. They build tiny local IPC and Parquet archives, synthetic cohorts, panel files and tournament records in temporary directories.

```sh
PYTHONPATH="$PWD:$PWD/../research/.parquet" OPENBLAS_NUM_THREADS=1 \
  python3 -B -m unittest -v rank2.test_regrade
```

After the corresponding measurement and main tournament reports are staged, run one CPU job per task. The main report must match the forecast hash, model order, cached deployment panel, task and K. The program recomputes both original policy means and the original signed gain to within 10⁻¹² before reporting any sensitivity results.

```sh
bash rank2/submit.sh grade-gsm 1 8 4G rank2/cpu.sh \
  python3 -m rank2.regrade deployment gsm \
  --main rank2/evidence/decision/gsm_main.json

bash rank2/submit.sh grade-college 1 8 4G rank2/cpu.sh \
  python3 -m rank2.regrade deployment college_math \
  --main rank2/evidence/decision/college_math_main.json
```

Omitting `--main` produces parser and judge diagnostics alone. The CLI also permits `pilot` without `--main`. It has no selection mode.

## Grading rule

[The parser](regrade.py) accepts a scalar-only response or a single terminal answer declaration. It recognizes `####`, an explicit answer phrase and a final `\boxed{…}` or `\fbox{…}`. One phrase or hash may introduce a box. The terminal literal permits a sentence period and balanced math or bold wrappers. Multiple declarations, multiple boxes, fenced code, selected uncertainty or negation cues, adjacent operators and unrecognized trailing content cause abstention. Responses longer than 262,144 characters and literal fields longer than 256 characters are unsupported.

Both reference and extracted answer must be a signed integer, finite decimal or simple rational with integer numerator and positive integer denominator. Braced TeX fractions are accepted. GSM8K alone allows properly grouped thousands separators. Units, explicit percent signs, equations, intervals, symbols and expressions in the literal are unsupported. Decimal and fraction digits are converted to exact rational numbers. No generated code, symbolic expressions or TeX are executed.

1. An unsupported reference makes every slot on that prompt unknown. Unsupported completions abstain individually.
2. Rational equality gives a pass.
3. For two unequal numbers \(a,b\), abstain if \(|a-b| \le \max(1,|a|,|b|)/10^4\). Also abstain if either reduced value is a terminating noninteger decimal needing \(r\) places and the difference is at most \(0.5 \times 10^{-r}\). Apply the same closeness checks to \((100a,b)\) and \((a,100b)\) to avoid treating a possible percentage convention as a clear disagreement.
4. Remaining supported mismatches give a fail. A failure here concerns only scalar matching. The parser cannot detect every conflicting sentence, interpret implicit units, or decide which approximation a question requests.

## Coverage, changes and bounds

Report prompt counts with supported keys, any coverage and complete coverage, slot counts, parser reasons and the paired grade counts among covered slots. `slot_rates` gives uniform slot probabilities. `by_judge` and `primary.policies` instead weight each slot by the probability it is selected. A grader may cover many slots yet miss most mass selected by a particular policy. All rates use every retained prompt. `agreement_given_coverage` alone conditions on covered mass and is null when that mass vanishes. `pass_to_fail` and `fail_to_pass` are unconditional probabilities. `hybrid` replaces covered grades only, retaining released labels elsewhere.

For each judge we use the same first-occurrence score cache as the main tournament. Let \(T\) be the original number of slots. For a slot with \(l\) lower scores and \(h\) scores weakly below it, the chance of winning a uniform subset of eight with uniform tie priority is

\[
p = \frac{\binom{h}{8}-\binom{l}{8}}{(h-l)\binom{T}{8}}.
\]

This independently computed mass must reproduce [the utility implementation](utility.py) for original labels, hybrid labels and coverage. Policy probabilities mix judges using the stored choice frequencies at budget 192. Exact duplicates within a prompt have one possible grade. We sum their choice mass before assigning an unknown label, keeping slot multiplicity in the original draw.

Let \(d_{it}\) be the difference in probability of selecting distinct text \(t\) for prompt \(i\) under `halveearly` minus `halvepair`. Let \(O_i\) and \(U_i\) index covered and unknown texts. With covered grades \(a_{it}\), the prompt-level lower and upper endpoints are

\[
\sum_{t \in O_i} d_{it} a_{it} +
\sum_{t \in U_i} \min(0,d_{it})
\quad\text{and}\quad
\sum_{t \in O_i} d_{it} a_{it} +
\sum_{t \in U_i} \max(0,d_{it}).
\]

Average each endpoint uniformly over prompts. Both endpoints are attainable under unrestricted binary assignments to unknown prompt-text grades, shared by the two policies. This worst-case interval holds covered alternate labels fixed, so the released contrast can lie outside it. Its width is the mean sum of absolute unknown probability differences. `unknown_flips_to_zero` is the smallest number of distinct unknown prompt-text labels whose change from the hybrid assignment can erase its sign. Sort harmful changes by absolute probability difference and stop at the first crossing. Zero indicates a tie and null indicates an unreachable crossing, with tolerance 10⁻¹² on the prompt sum. Read this count alongside `unknown_distinct_texts`.

The field `primary.estimate` includes released and hybrid gains, their paired shift (hybrid minus released), and the two endpoints. Values are probabilities or probability differences. Multiply by 100 for percentage points. Each `conditional_p95` is the 2.5th and 97.5th percentile of the corresponding statistic in 4,096 paired deployment-prompt bootstrap draws, seed 6102481. These diagnostics condition on the observed selection frequencies and candidate pools. They omit selection uncertainty, simulator noise and shared grader error. Endpoint percentiles do not imply a simultaneous confidence interval. Worst-case bounds and bootstrap variability answer separate questions.

## Outputs

The wrapper creates `.bench/rank2/$SLURM_JOB_ID/`. Existing output files are never overwritten.

* `<task>_<part>_regrade.json` contains aggregates and hashes only. Check the job completion marker before promoting this file.
* `<task>_<part>_regrade.npz` is private. Rows and slots match `rank2.panel.load(task, part)` exactly. `alternate` is int8 with −1 unknown, 0 fail, 1 pass. `observed` is the Boolean mask, `hybrid` holds binary uint8 labels, `supported_keys` is a Boolean per prompt and `panel_sha256` binds the arrays to the original panel. Load with `allow_pickle=False`. Never publish this file or treat the −1 sentinel as a grade.
