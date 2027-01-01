# Forecast campaign handoff

Work from the root of the paper1-eplus checkout. This track has no dependency in the E+ build. Start with [the decision](reports/decision.md), then [development rationale](research_plan.md), [B1 protocol](protocols/B1.md), [frozen predictions](protocols/B1.json), [outcome tables](reports/B1_tables.md), [all attempts](reports/runs.csv) and [staged outline](outline.md). The reserve has been opened for B1 only. Do not relaunch the submission loop against it.

## Order of evidence

1. Commit 6e60bced records the development plan and both collection paths. De-duplicate with banks.py, log every draw before selection with collect.py and score using sources pinned in reports/A_frame.json and reports/B_frame.json. Complete a draw even when it fails. Split A by normalized problem, B by article and normalized question. A uses the project's GenSelect parser and direct index training. B uses the official [SQuAD 1.1 distribution](https://rajpurkar.github.io/SQuAD-explorer/) in a retrieval adaptation, using train-v1.1.json and dev-v1.1.json under the local names train.json and dev.json. The normalizer follows the punctuation, article, case and whitespace rules, with an explicit nonempty-output check. Ranks are computed over each split's articles separately. An answer match certifies the text criterion only. See banks.py for the lexical score, fallback and tie order.
2. Teacher Mistral Small 24B. Develop Qwen3-8B on 256 accepted solution lists or 512 accepted passage examples. Use the same seed, optimizer steps, batch order, target identity, loss denominator, adapter initialization and evaluation prompts across arms. On lists remap the index with the proposal. On passages preserve exact answer strings. In each case the deployment prompt changes only across the named views, never with training arm. Pilot fit receipts use rank 8 query/value adapters, scale 16, AdamW, three-step warmup to 0.0001, clip 1, batch 8. A has 32 updates and a normalized candidate-index objective. B has 64 updates and answer-token loss including stop. Input lengths can differ by assignment, so equal update budgets need not mean identical FLOPs.
3. Version ea7dfb15 reran both B pilot seeds and both assignments after a nonfinite gradient on a left-padded causal input. All legacy runs stay recorded. The original Qwen generator inherited model sampling defaults. The exploratory estimate was 4.43 points. Commit d014ccf2 preserves these outputs. Explicit greedy evaluation of the saved adapters and frozen readers supersedes this pilot and is the only development estimate used by B1. Do not replace the fixed original teacher data. A scores the selected index against pass_ids. The shared inference helper's console accuracy compares to an empty tuple and has no meaning for this task. All grade checks use the actual chosen proposal.
4. Predictions were written at 22:08:24 UTC on January 1, committed at 22:08:35 in ff404464c738e3070e1889fe419e5d88c7d79736. The first B1 Slurm job started at 22:08:53. The five Qwen replay jobs are 8175398, 8175399, 8175401, 8175402 and 8175403. OLMo calibration 8175404 was frozen and unadapted. The learner family was held out from pilot adaptation, not from all probes. Each frozen probe uses 128 labeled questions with both ranks. The slope uses 384 Qwen evaluation questions, two paired fits and the two ranks. Margin cutoffs and support rates use 1,024 calibration questions. The frozen probe is contained in that calibration set. Identical calibration access is permitted to the simple rules. They often use less information. The new audit has no inference-time calls, but requires a development learner and labeled calibration. See budget.py, B1_power.json and protocols/B1.md for the precision assumptions before outcomes.
5. Each of 25 B1 fits stores loss history, model metadata, prompt and answer records, saved adapter, exact responses, call durations and peak memory. The ledger includes failures and replacements. Four CUDA startup failures received exact same-seed H200 replacements. The original lock and all its hashed paths remain unchanged. read_B1.py excludes only the training sidecar from an overly broad filename wildcard in evaluate.py. One unique outcome per planned cell is still required. The filename adapter changes no measurement or exclusion. The frozen comparison 8175547 is descriptive. The cost count includes all failures and the reference run.

## Verification

From the repository root, portable replay uses only the committed numeric CSV, JSON and NumPy.

```bash
OPENBLAS_NUM_THREADS=1 python3 research/forecast/scorecard.py
git diff -- research/forecast/reports/B1_tables.md
```

On ICE use the retained files in .bench/forecast for the full replay. The list prompt renderer requires the staged environment with PyArrow. In the commands below load the project environment on a compute node or use jobs/v4_submit.py with --cpu as in run 8175752. Run sequentially to avoid overlapping report writes.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python3 research/forecast/pilot_analysis.py A 8175193 8175194 8175195 8175197 8175198
python3 research/forecast/collection_check.py
python3 research/forecast/pilot_baselines.py
python3 research/forecast/read_B1.py ff404464c738e3070e1889fe419e5d88c7d79736
python3 research/forecast/outcomes.py
python3 research/forecast/verifier_check.py
python3 research/forecast/scorecard.py
```

* collection_check.py compares prefilter and postfilter records, randomized presentations, grades and answer identity, then exports both collections and all A pilot scores. Candidate and passage indices are zero-based in collector orders. B1_assignments.csv uses ranks one and two, with zero for absence. Digests of generated answers identify the matching contract, without publishing any texts. The bank manifests contain identifiers for all four splits. The A reserve has no model outputs.
* evaluate.py recomputes every B1 exact match and verifies label, prompt, question, group, update and initialization matches. outcomes.py independently checks the same-document and invisible-bit control, exports inputs to scorecard.py and compares repeated grades. The normalized-answer occurrence column is an imperfect evidence proxy. The scoring program independently reproduces the primary and per-cell bootstrap intervals, the predictor MAEs and adjusted policy intervals from the CSV. The bootstrap treats article and paired seed as the two sampling units, conditional on one collection. Only five training draws support seed uncertainty. No inference across families or teachers follows.
* The original Slurm command, allocation and log hash are in runs.csv. The checkout SHA in a job log is a pointer to its environment at launch, not proof that an uncommitted development file was identical. The gate relies on the explicit B1 file digests, commit and adapter receipts. Paths in raw receipts are local. Do not release identifying information, model prompts, private logs or checkpoints. Only the separately assembled E+ bundle is prepared for an anonymous reviewer.
