# Retrospective sensitivity of the archived acceptance bits

The [expansion study](../prereg/rank2_expansion_v1.md) already disclosed its outcomes. This check asks how much the **reported point estimates with frozen decisions** move under explicit changes to KOR-Bench and FinQA grades. The original joint superiority claim failed. This diagnostic neither retests that claim nor estimates correctness under a newly trained policy. Its design used the public evaluator code and earlier methods audit. There was no inspection of archive rows to tune parsing.

## Run and provenance

Run the synthetic tests with `OPENBLAS_NUM_THREADS=1 python -B -m unittest rank2.test_parser_stress -v`. On the original checkout with staged private inputs the CPU job is

```bash
bash rank2/submit.sh id-parser-stress 1 20 10G rank2/cpu.sh python -B -m rank2.parser_stress
```

The output `$RANK_PRIVATE/parser_stress.json` contains aggregates only. The program pins the auxiliary selection, expansion forecast and assessment by SHA-256 and traces the two panels to the [archive revision](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/b95870f9e60c589e82f7972c91ffa8de9ca89f85) through the enrollment, bank and stage manifests. It verifies the archived source files, system order, prompt and answer representation, item and group digests, historical grade digest and the stored score report for the historical Pair judge. The first maximum in historical order wins each prefix. All 20 prefix actions must hash to their commitment. H, S and A use widths 1, 4 and 20. All six assessment estimates for the two panels and their five-task rollup must reproduce within `1e-8` percentage points. No other panel's raw data are read.

## Independent text check

The [collector](https://github.com/ynulihao/LLMRouterBench/blob/15deef1027f4ea9f32482954fd91930369f1e0f1/data_collector/runner.py#L235-L271) distinguishes model text, extracted prediction, ground truth and acceptance. The [pinned code](https://github.com/ynulihao/LLMRouterBench/commit/15deef1027f4ea9f32482954fd91930369f1e0f1) postdates the archive. Its failure modes motivate diagnostics without establishing which code path generated any given bit.

Use the locked pre-tokenization answer, the trimmed suffix following the final `</think>` if present. The original evaluator may have seen additional text, and long judge inputs may have been truncated. Require a single shared nonempty target across the 20 records. Consider one terminal marked answer with at most simple wrappers, a short optional final-line answer cue, and an optional trailing period. Abstain on repeated answer markers, code fences, incomplete thought tags, overlong responses, malformed terminal answers and unsupported syntax. Earlier unmarked contradictions, copied demonstrations and invalid reasoning remain possible. The text proposal does not consult the archive prediction or grade. Only diagnostics use the stored prediction. The implementation never evaluates generated code, LaTeX, mathematical expressions or financial programs.

**KOR-Bench.** The [wrapper](https://github.com/ynulihao/LLMRouterBench/blob/15deef1027f4ea9f32482954fd91930369f1e0f1/evaluation/KORBench/korbench.py#L79-L107) uses rule-specific examples and passes question type, rule and index to the grader. Its returned fields omit those dispatch arguments. [Dispatch](https://github.com/ynulihao/LLMRouterBench/blob/15deef1027f4ea9f32482954fd91930369f1e0f1/evaluation/KORBench/eval_utils.py#L233-L301) includes puzzle, normalization, alternative-answer and symbolic checks. For some operations [extraction](https://github.com/ynulihao/LLMRouterBench/blob/15deef1027f4ea9f32482954fd91930369f1e0f1/evaluation/KORBench/eval_utils.py#L57-L73) strips brackets before [a second extraction](https://github.com/ynulihao/LLMRouterBench/blob/15deef1027f4ea9f32482954fd91930369f1e0f1/evaluation/KORBench/eval_utils.py#L126-L148) that rejects a bare result.

* Propose acceptance only for an exact case-sensitive terminal `[[literal]]` match to the target after trimming and removing the target's optional double brackets. Exclude recognizable missing values, lists, alternative separators and nested brackets. Abstain on every mismatch. This one-sided check cannot find false acceptances or handle general equivalent solutions.
* The broad signature is a nonmissing extracted prediction without brackets or a box. The narrow replacement requires a rejected exact match and that bare prediction matching the displayed literal. Other causes of a bare prediction are possible.

**FinQA.** The [wrapper](https://github.com/ynulihao/LLMRouterBench/blob/15deef1027f4ea9f32482954fd91930369f1e0f1/evaluation/FinQA/finqa.py#L75-L121) compares extracted answers via MathD or symbolic tests, then allows a match under rounding each side's first decimal substring to zero places. This differs from [upstream program evaluation](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py).

* Require terminal `\boxed{literal}` with a yes/no or a signed decimal, including standard US thousands groups and an optional dollar or percent marker. Accept exact rational equality in the same displayed unit, or matching yes/no ignoring case. Reject opposite yes/no. Abstain on formulas, mixed units or financial words, and differences that might reflect displayed precision or scale.
* For distinct numbers in the same unit, propose rejection only if `|f x - y| > (f d_x + d_y)/2 + 0.02 max(|f x|, |y|)` for **every** `f = 10^k` with `k` in `{0, ±2, ±3, ±6, ±9}`. Here `x` is the displayed answer, `y` the target and `d` the place value of the last displayed digit. For example, 0.10 and 0.40 pass this separation test despite both rounding to zero, whereas 0.10 and 10 trigger abstention. Half-unit intervals, the extra 2% margin and alternate percent or reporting scales are analyst-chosen guards. No validated error probability attaches to them. The question, implicit units, table and arithmetic are never reinterpreted. Even well-separated literals may have alternative semantic readings.
* The broad signature requires distinct prediction and target strings with the same zero-place rounded first ASCII decimal substring. Only this diagnostic uses floating-point rounding. The narrow replacement requires archive acceptance, a proposed rejection, that signature and agreement of the extracted prediction with the displayed literal including unit and precision. Other evaluator branches can also accept such a pair.

## How to read the aggregate

`panels.<task>.history` and `assessment` give unweighted grade counts, including every abstention, disagreements in both directions, extraction signatures and a breakdown by parser reason. Coverage depends on answer format and on matching the target in KOR-Bench. A disagreement fraction among parsed slots cannot estimate the population error rate. History is descriptive only. The assessment also reports the same counts on each policy's selected slots, and on slots with nonzero coefficients for each contrast. If S and A choose the same slot, any change there cancels. The active counts, fully parsed active rows, and rows whose contribution rises, falls or stays unchanged despite disputed slots describe that distinction.

Values use percentage units with equal mass per normalized origin and equal weight across its rows. `archive` is the frozen estimate. `hybrid` replaces grades on covered slots and leaves every abstention at its archive bit. `delta_pp` measures the resulting shift. `narrow` replaces only the directionally and textually aligned disagreements above. The other three tasks enter `five` only through their already published three-task mean. All assumptions concern the assessment bits for the two named tasks, with historical fits and every action fixed.

| Bounds key | Fixed grades | Free grades |
|---|---|---|
| `disputed` | Archive elsewhere | Disagreements only |
| `signature_or_dispute` | Archive elsewhere | Broad signature or disagreement |
| `trust_parses` | All proposed grades | Abstentions |
| `agreements_only` | Parsed agreements | Disagreements and abstentions |
| `unrestricted` | None in the two panels | Every slot in the two panels |

Each interval is sharp for its own statistic under independently assignable binary grades. It is a sensitivity range, without sampling uncertainty or a claim that all endpoints can occur jointly. In particular, identical texts in separate slots need not share a replacement. With signed selection mass `c` and base bit `y` the possible change on a free slot is zero or `c(1−2y)`. Add negative changes for the lower endpoint and positive changes for the upper endpoint. The two-panel bounds average with the fixed other-three contribution to give the five-task bounds.

Per-panel `min_slots_to_erase` counts the fewest free flips that can take the scenario's baseline to zero or through it. `min_rows_to_erase` permits any free flips within each changed row. Sort detrimental change magnitudes in descending order, first summing them within rows for the row calculation. The shortest prefix reaching the absolute baseline is optimal by exchange. Zero means an initial tie and null means impossible. The baseline is `hybrid` for `trust_parses` and `archive` otherwise. Rows sharing a query have linked weights but remain separate edit units. None of these exercises addresses errors in target strings, historical choices or policy refitting without additional assumptions.
