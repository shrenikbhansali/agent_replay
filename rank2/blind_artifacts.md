# Checking the inverse ranking certificates

Use the directory with `manifest.json` as the working directory. Start with **`check`**. It reports exactly which claim it checked. A package containing `witness.json.gz` supports the real arithmetic check offline with Python 3.10 or newer. A package without that file checks integrity only until source reconstruction. The commands below never invoke a numerical optimizer. Use `-B` to avoid adding bytecode files to the package.

~~~bash
python3 -B -m rank2.bundle_audit check
python3 -B -m rank2.bundle_audit selftest
python3 -B -m unittest rank2.test_verify_bands rank2.test_verify_prefix
~~~

For an authenticated comparison, first compare the SHA-256 of `manifest.json` with the value printed separately in the submission. Inspect the small Python files before running them. If the submission supplies the hash, append `--pin HASH` to `check` or `source-gsm`. Append `--details` for exact band endpoints and the full optional budget audit. A hash supplied solely alongside the files detects accidental changes and provides no independent provenance. The checker rejects extra files, symlinks, edited code, changed payloads and duplicate JSON keys. Keep downloads, virtual environments and terminal logs outside this directory.

The tests are synthetic. They enumerate small weak orders and subsets, check credits and assignment costs, and reject corruptions including cuts through ties and reusing the same row. The self-test also checks that an anonymized budget witness replays after its original row indices are removed. These tests can run directly in the original source checkout.

## Reading the result

* `task` and `part` identify the population and role. Each package covers just one role.
* `arithmetic.verified` counts successful objectives. A key such as `8_2/order` means subset size 8 and at most two changed score entries per row and judge. `order` and `leader` refer to different constructions. Each successful construction certifies all `rankings_per_certificate` orders, with separate possible score tables for different orders. Empty configurations make no impossibility claim.
* In `arithmetic.results` divide `min_gap_num` and `lead_num` by `d` to get the smallest adjacent and top-two gaps over the actual bijections of judges to bands. Multiply by 100 for percentage points. The conservative extrema in `--details` can use the same judge twice. The exact numbers in `results` require distinct judges for adjacent bands. `total_cells` and `total_model_rows` are separate maxima across bijections. The latter counts a prompt once for each changed judge.
* A `prefix` entry checks a separate witness at full pool size under additional budget disclosures. `anchors` lists those budgets. `digits` counts decimal places in percentages, rounded independently to nearest with ties to even. A null value demands exact equality. `worst_gap_num` and `worst_lead_num` use denominator `d`. In the detailed report, `max_abs_num` divided by `denominators` gives the maximum absolute change at each budget before rounding. Absence of `prefix` means this package checks no such extra claim.

## Optional source check for GSM8K

This is a stronger, independent check of the origin of the arithmetic inputs. It works even in a GSM package with no witness file. It needs a little-endian machine, NumPy and PyArrow, with no model weights or accelerator. Python 3.10, NumPy 1.24.3 and PyArrow 18.1.0 are suitable for running the code. Use an existing local snapshot of the [pinned public source](https://huggingface.co/datasets/hecboar/quantized-verifiers-bon/tree/eaa2378751bd37344cd7119283dbd63a75faa539) if available. The following optional network step requests only the item table, one evaluation candidate table and six matching score tables. See the [Hub download guide](https://huggingface.co/docs/huggingface_hub/en/guides/download). It requires `huggingface_hub`.

~~~bash
python3 -B - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="hecboar/quantized-verifiers-bon", repo_type="dataset",
    revision="eaa2378751bd37344cd7119283dbd63a75faa539",
    local_dir="../quant-inputs",
    allow_patterns=["data/items.jsonl",
                    "store/candidates/qwen2.5-1.5b__eval.parquet",
                    "store/scores/qwen2.5-1.5b__*__bf16.parquet"])
PY
~~~

From the generated GSM package run the following command on a CPU.

~~~bash
OPENBLAS_NUM_THREADS=1 python3 -B -m rank2.bundle_audit source-gsm ../quant-inputs
~~~

The command checks all eight file hashes, selects the 800 eligible GSM8K test items, normalizes their prompts and orders them using the fixed cohort salt. It reserves the first 160 for the pilot, the next 320 for selection and the remaining 320 for deployment. The ordered role IDs must match the original cross-source cohort hash. This shortcut can fail if another source changed the canonical text of a near-duplicate cluster. In that event obtain `split.json` by regenerating the full cohort with the original `rank2.cohort` and pass `--split PATH`. Never accept a substitute sample or ship that file with the anonymous package.

The checker builds the original 32-slot panel by joining on question and candidate, checks its fingerprint and validates duplicate grades. It then recomputes all standard band constructions before inspecting any supplied histogram. Both the full summary containing digests of the indexed edits and the anonymous histogram must match their separate commitments. If present, an extra prefix witness is replayed against the reconstructed histograms. Its original search is unnecessary. No raw panel, scores or cuts are written. An exact digest mismatch stops the check. The procedure tests the fixed sample and archive labels. It does not independently grade the responses or repeat the full cross-source deduplication.

The CollegeMath package has a different provenance boundary. Two columns depend on local inference. A recipient of a CollegeMath histogram can check its arithmetic offline. Independently checking its source requires the original panel pipeline and matching model outputs. Changes to inference arithmetic or tie patterns may prevent byte-level reproduction. A CollegeMath package without a histogram provides commitments and synthetic tests only.

## Why the small witness suffices

`rank2/verify_bands.py` is the standalone arithmetic checker. One may also run `python3 -B -m rank2.verify_bands --replay witness.json.gz` to inspect its result without the wrapper. The wrapper additionally checks file digests, the expected report and any `prefix.json.gz` records.

1. Group rows by source stratum and pass count. Within each group and judge count the distinct descending words of score ties. Each block stores only `[number passing, number failing]`. A record stores this word, its multiplicity and changes `[claim, band, cut length, multiplicity]`. Claims enumerate nonempty objectives in sorted configuration and objective order. A single anonymous permutation of judges is retained across groups. Original row indices, prompt or response text, slot identifiers, judge names, scores, hidden states and gradients are absent from the witness.
2. Assign changes to distinct copies within each word, separately per judge and band. The checker rejects excess demand. A cut moves a nonempty prefix of whole blocks to the bottom. Translating the smaller side across the other alters exactly `min(c,T−c)` scalar entries while preserving all ties. Since judges can change scores independently, one need not know which row in one judge's histogram corresponds to a row for another judge. Every valid assignment lifts to the original rows with those words. The argument would fail for a shared cap on unique prompts across judges or a requirement that a particular learned model realize the changes.
3. For each changed word, the checker computes the change matrix of doubled credits over pass–fail blocks and verifies that every rectangle contrast vanishes. The matrix is additive in its row and column. Under uniform exposure on each side any indexed comparison with those margins has the same mean change as the full grid. The verifier checks cancellation of grid sums by stratum, pass count, judge and band. This covers equally weighted prompt means or totals with equal comparison counts within each group. Individual comparisons and prompt totals can change.
4. For each subset size, count the choices of passing and failing slots in the highest occupied block, with all other selected slots below it. Weight each choice by the passing fraction among the selected top ties. Integer scaling by the least common multiple of 1 through `T` gives exact numerators. All judges must reach each ordered band and neighboring bands must be strictly separated. Any bijection of judges to bands then gives a distinct feasible order. These are constructive bounds. The search need not find the largest possible gap or cheapest possible edits.
5. Optional prefix records use `[band, anonymous judge, group, word ordinal, cut length, multiplicity]`. `rank2/bundle_audit.py` rebuilds a synthetic realization of the same column histograms with artificial slots and integer levels. `rank2/verify_prefix.py` independently integrates a tie-averaged grade at each rank against the exact subset rank weights. The anonymous result must equal the digest of the original verification after dropping input hashes and sorting per-judge summaries. Both supported panels have one source stratum. A repeated pass count across strata causes rejection in this extension.

An unchanged word contributes to the baseline utility and to the capacity available for edits. Publishing just aggregate gap endpoints or net changes would ask the reviewer to trust both the baseline and the feasibility of the edits. This histogram preserves both. Replay establishes the claim conditional on the supplied words. A separate source check establishes which archive produced them. The histogram does not guarantee anonymity against linkage. A rare weak order, a unique pass count, or a column pattern could be recognized by someone with the source.

## Building the companion from the original checkout

The commands in this section are for the original checkout with the fixed evidence files. The builder stages a fresh local directory under `.bench/rank2` with owner-only access, a file allowlist and a manifest. It performs no upload, archiving or distribution. Its default contains only code, this guide and commitments. Each file entry in `manifest.json` is the SHA-256 of the file bytes. The pack commitment covers uncompressed canonical JSON with sorted keys, compact separators and Python's default ASCII escaping.

~~~bash
python3 -B -m rank2.bundle_audit assemble .bench/rank2/review-gsm-source \
  --task gsm --part deployment
~~~

For a private arithmetic rehearsal after regenerating the original panel, use the following command in the source checkout's CPU environment. Without `--cuts-file` it regenerates all standard constructions. For a faster check append `--cuts-file PATH` pointing to the matching local `*_cuts.json`. To include an additional successful budget proof append `--prefix-proof PATH` pointing to a local `*_proof.json` with its sibling `*_prefix.json`. This flag can be repeated. Original indexed edits, job logs, repositories and model metadata are never copied. The builder validates both the raw and anonymous versions before staging a prefix.

~~~bash
python3 -B -m rank2.bundle_audit assemble .bench/rank2/review-gsm-local \
  --task gsm --part deployment --with-witness
cd .bench/rank2/review-gsm-local
python3 -B -m rank2.bundle_audit check --details
~~~

Choose `--part selection` for the other role. A separate private build with `--task college_math` uses the same procedure for CollegeMath, subject to the release considerations below. The command prints the package sizes and manifest SHA-256. Keep that hash outside the package for an independent comparison. Rehearse the exact submission copy in a clean environment before describing its contents. Put the command, artifact location and manifest pin beside the paper's main inverse result and ensure reviewers actually receive the files.

## Provenance and release decision

The recommendation for blinded review is a GSM package with code and commitments plus a histogram when its attribution, distribution terms and linkage risk have been reviewed. The code-only GSM route is available if permission or confidentiality is uncertain. Keep CollegeMath separate and local pending a specific assessment of the intended use. A package for one task conveys no permission to redistribute the other. A rights holder or qualified reviewer should resolve any legal uncertainty.

* **GSM8K.** H. Borobia, E. Seguí-Mas and G. Tormo-Carbó, [Quantized reward-model verifiers in Best-of-N mathematical answer selection](https://github.com/hecboar/quantized-verifiers-bon/blob/v1.0-submission/paper/main.pdf), [repository](https://github.com/hecboar/quantized-verifiers-bon/tree/v1.0-submission), [archived dataset and terms](https://huggingface.co/datasets/hecboar/quantized-verifiers-bon/blob/eaa2378751bd37344cd7119283dbd63a75faa539/README.md#L53-L64). The card explicitly licenses scores, annotations and tables under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en). The original questions come from [Cobbe et al.](https://arxiv.org/abs/2110.14168). The transformation here selects a cohort, caches duplicate-text scores, reduces scores and annotations to counted weak orders of grades, and adds aggregate rotation witnesses. It distributes no question or generated text. Preserve source, creator, license, warranty and other supplied notices and this description of changes when sharing a derivative. Check that the distribution arrangement adds no restrictions to the licensed material. Avoid implying endorsement.
* **CollegeMath.** The [NVIDIA AceMath-RewardBench card](https://huggingface.co/datasets/nvidia/AceMath-RewardBench/blob/4dcc58ef82ddc5915be91f9b4f2c18c8b503a0e4/README.md#L2) specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en). [Its model notice](https://huggingface.co/datasets/nvidia/AceMath-RewardBench/blob/4dcc58ef82ddc5915be91f9b4f2c18c8b503a0e4/README.md#L109-L110) also references [upstream terms](https://openai.com/policies/row-terms-of-use/). See [Liu et al.](https://aclanthology.org/2025.findings-acl.206/) and [Tang et al.](https://proceedings.mlr.press/v235/tang24k.html). This variant adds local scores before the same histogram transformation. Consider the [first](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B/blob/e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc/README.md) and [second](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.2-1B/blob/b755d39d962b7f92117cfe386d8943cf691f16fb/README.md) local scoring model cards and the [Llama 3.2 license](https://www.llama.com/llama3_2/license/). No model materials are included. Verify a qualifying noncommercial purpose, attribution, applicable upstream conditions and the recipient's terms before sharing a derived histogram. Removal of identifiers alone does not resolve database or contractual rights.
* **RewardBench 2.** The [source dataset](https://huggingface.co/datasets/allenai/reward-bench-2/blob/7ff08853b0d5686e79b13fda8677024f566a104a/README.md) cites [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). That license governs the database and does not automatically cover all contents or third-party results. I found no express license for the [pinned score archive](https://huggingface.co/datasets/allenai/reward-bench-2-results/tree/b19c7033e964187d12e74a43a07f2d727a3d37e5). This builder excludes those results.

For review, follow the [ARR instructions on two-way anonymity](https://aclrollingreview.org/cfp#instructions-for-two-way-anonymized-review) and [author checklist](https://aclrollingreview.org/authorchecklist). Prefer the submission system's anonymous supplement. Inspect the final files and container metadata for names, author-account links, ownership, paths and timestamps. Preserve attribution to third-party sources. Use no author-controlled download tracking. Keep the proof and key results understandable from the submission itself.
