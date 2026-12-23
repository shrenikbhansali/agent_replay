# Reproduction guide

All paths here start at research/. All ax batches are development. No historical reserve, official test case or previous blind forecast is part of a new fit.

**Wave closed on 23 December 2026.** [Accounting and artifact hashes](../results/accounting.json) cover 291 Slurm jobs including retries, dependent checks and staging. 277 completed, ten failed and four were canceled. The failures and their replacements are documented below. Total elapsed GPU usage was 14.845 hours including failed attempts. The 34 batch manifests requested 89 H100 and 23 H200 jobs, plus separate setup tests outside the manifests. All 96 ALFWorld student, baseline and controller evaluations have checked receipts, with 11,520 episodes and 227,935 commands. Episodes repeat the same starts across policies.

## Sources and studies

| Study | Design and worker | Output |
|---|---|---|
| 1153 | [Plan](../../../notes/1153_pre.md), [collectors and verifier](../../../src/teacher1153.py) | [720 attempts](../../../results/program/1153/checked.json), [paired estimates](../../../results/program/1153/paired.json), [report](../../../notes/1153_results.md) |
| 1154 | [Plan](../../../notes/1154_pre.md), [student and interactive scoring](../../../src/student1154.py), [Phi microbatch](../../../src/micro1154.py), [Mistral microbatch](../../../src/mistral1154.py) | [Fits by job](../../../results/program/1154/). A completed directory contains the loss trace, GPU setup, adapter and environment receipts. A separate CPU job writes checked.json. |
| 1155 | [Official AppWorld verification](../../../src/apps1155.py), [job wrapper](../../../jobs/apps1155.sh) | [Reference checks](../../../results/program/1155/7901951/checked.json), 90 training and 57 development tasks in 30 and 19 scenarios. No agent score. |
| 1156 | [Plan](../../../notes/1156_pre.md), [WebShop collection](../../../src/shop1156.py) | [Receipts](../../../results/program/1156/) for bank 7902007, probe 7902009 and development 7902011. Each checked by the next CPU job. |
| 1157 | [Plan](../../../notes/1157_pre.md), [adapter exchange, legal decoding and repetition guard](../../../src/guard1157.py) | [Re-evaluations](../../../results/program/1157/). Match by parent GPU ID. Keep one accelerator class per family. |
| 1158 | [Gemma staging](../../../jobs/gemma1158.py), [unified model](../../../src/unified1158.py), [exchanges](../../../src/swap1158.py) | [Model pin](../../../env/gemma412.json). Same task and training receipts as 1154 and 1157. |
| 1159 | [Plan](../../../notes/1159_pre.md), [listing choice](../../../src/purchase1159.py), [native checkout](../../../src/checkout1159.py) | [Choice, checkout and score receipts](../../../results/program/1159/). Scores require the additional checkout stage. |
| 1160 | [Plan](../../../notes/1160_pre.md), [matched practice schedules](../../../src/mix1160.py), [report](../../../src/report1160.py) | Student and exchange job directories as above. The report omits unchecked runs and exchanges without a checked parent. |
| 1161 | [Format and content controls](../../../notes/1161_pre.md), [substitution worker](../../../src/replace1161.py) | [Empty or hash suggestions](../../../results/program/1161/). Use the variant field in pins. |
| 1162 | [Protocol](../../../notes/1162_pre.md), [fixed lexical recommendation](../../../src/evidence1162.py), [copy control](../../../src/copy1162.py), [paired analysis](../../../src/report1162.py) | [All orders and reports](../../../results/program/1162/). See [preview results](../../../notes/1159_results.md) and [advice results](../../../notes/1162_results.md). |
| 1163 | [Constant-message design](../../../notes/1163_pre.md), [worker](../../../src/marker1163.py), [exposure counts and joint resampling](../../../src/schedule1163.py), [two deployment settings](../../../src/deploy1160.py), [reader](../../../src/scorecard1163.py) | [Snapshot](../../../results/program/1160/wave1.json), [placement](../../../results/program/1160/placement_wave1.json), [deployment](../../../results/program/1160/deployment_wave1.json) and [interactive table](../results/explore.html) |
| 1164 | [Design after the opening imbalance](../../../notes/1164_pre.md), [worker](../../../src/opening1164.py), [opening and family checks](../../../src/report1164.py) | [Paired results](../../../results/program/1160/opening_wave1.json). Both training masks agree with the randomized one at every presentation of turn zero. |
| 1165 | [First-command design](../../../notes/1165_pre.md), [initial observations](../../../src/start1165.py), [agreement](../../../src/report1165.py), [controller contrasts](../../../src/recovery1165.py) | [Reference](../../../results/program/1165/7903581/checked.json), [agreement](../../../results/program/1165/agreement_wave1.json) and [guard gains and losses](../../../results/program/1165/recovery_wave1.json) |
| 1166 | [Forecast before the new stream](../../../notes/1166_pre.md), [allocation and deployment](../../../src/stream1166.py), [paired results and archive overlap](../../../src/report1166.py) | [Allocation](../../../results/program/1166/allocation.json), [run receipts](../../../results/program/1166/) and [forecast report](../../../notes/1166_results.md). Different 120 scenarios. Keep separate from the 1154 probe. |

From research/ use `source env/activate.sh` then `python3 -B src/report1160.py`. To write an immutable receipt give a new alphanumeric name as its argument. This reconstructs matched labels, checkpoints, task pairs, deployment interactions and room bootstrap estimates from verified receipts. Use `python3 -B src/compare1154.py` without arguments for the scripted collector comparison. The CPU scoring check reconstructs the environment, inputs, bills and interpretation of the saved outputs. It does not repeat the neural forward pass.

## Batch map

The manifest is jobs/axNNN.json. The corresponding logs/checkin1/axNNN/receipts.jsonl records submission arguments, source hashes and accepted IDs. Run `python3 jobs/checkin1.py ax001 --status` for example. Inspect actual receipts before a retry.

| Batch | Intervention |
|---|---|
| [001](../../../jobs/ax001.json) | Untrained OLMo 3 7B, Granite 3.3 8B, Phi-4 14B and Mistral Small 24B |
| [002](../../../jobs/ax002.json) | Four student arms on OLMo, Granite and Phi. All four initial Phi jobs failed with GPU memory exhaustion. |
| [003](../../../jobs/ax003.json) | All four Phi retries at 2,304 microbatch tokens, plus legal and repetition controls on untrained OLMo and Granite |
| [004](../../../jobs/ax004.json) | Mistral students with 2,560 microbatch tokens. The pinned legacy tokenizer emitted a regex warning. Treat these comparisons as exploratory and run a sensitivity check with the corrected tokenizer before publication. |
| [005](../../../jobs/ax005.json), [008](../../../jobs/ax008.json), [010](../../../jobs/ax010.json), [016](../../../jobs/ax016.json) | Deploy the two memory students with hints on OLMo, Phi, Granite and Gemma respectively |
| [006](../../../jobs/ax006.json), [008](../../../jobs/ax008.json) | OLMo WebShop direct, inspected and membership-only conditions. Orders in six blocks of 64, jobs 7902697–7902702. Report job 7902803. |
| [007](../../../jobs/ax007.json) | Gemma 4 12B matched memory students |
| [009](../../../jobs/ax009.json), [012](../../../jobs/ax012.json), [015](../../../jobs/ax015.json) | Randomized and targeted mixing, then re-evaluation of the randomized adapter with assistance |
| [011](../../../jobs/ax011.json) | Unassisted legal decoding for both OLMo students |
| [013](../../../jobs/ax013.json) | OLMo paired training seed 115402 |
| [014](../../../jobs/ax014.json) | Empty and alternative suggestions for OLMo and Phi |
| [017](../../../jobs/ax017.json) | OLMo targeted schedules with the empirical hint restored |
| [018](../../../jobs/ax018.json) | Granite preview replication, checkouts 7903179–7903184 and report 7903185 |
| [019](../../../jobs/ax019.json), [020](../../../jobs/ax020.json), [021](../../../jobs/ax021.json) | OLMo WebShop advice, inspection and direct practice, checkouts 7903188–7903193 and report 7903194 |
| [022](../../../jobs/ax022.json), [023](../../../jobs/ax023.json) | OLMo paired seed 115402 across schedules |
| [024](../../../jobs/ax024.json) | OLMo constant messages in the identical three schedules. Retain the schedule counts even though the message never identifies a location. |
| [025](../../../jobs/ax025.json), [026](../../../jobs/ax026.json) | Phi seed 115401, OLMo seed 115403 across schedules |
| [027](../../../jobs/ax027.json), [028](../../../jobs/ax028.json) | Mistral with help restored, then OLMo with opening masks held fixed |
| [029](../../../jobs/ax029.json) | Granite and Phi WebShop recommendation tests. Checkout and aggregate jobs 7903313–7903319 and 7903320–7903326. Independent buyer 7903330. |
| [030](../../../jobs/ax030.json), [031](../../../jobs/ax031.json), [032](../../../jobs/ax032.json) | Redeploy the OLMo second and third seeds and all three Phi schedules with the empirical location hint |
| [033](../../../jobs/ax033.json) | OLMo trained with the hint always visible or always omitted, under legal decoding with a repetition guard |
| [034](../../../jobs/ax034.json) | OLMo and Phi in a separate stream, receiving the empirical hint or no hint for each of five frozen practice strategies. GPU and dependent CPU jobs 7903731–7903770. |

## Verification and reruns

The [report stages](../../../jobs/ax_reports.py) ran after the associated replay jobs. Job 7903845 verified the primary panel. Job 7903846 verified the new collection stream. Job 7903847 combined both panels and [tested the interactive view](../../../logs/ax1166combined-7903847.log) in offline Chrome at widths of 390 and 1,200 pixels. The [stream table](../../../src/table1166.py) cross-checks the two sets of paired outcomes for its task-mix sensitivity analysis.

From research/ use `python3 -B jobs/ax_status.py --live` for Slurm accounting across accepted batches and auxiliary receipts. The first Phi attempt in ax002 exhausted memory. Its four dependent verifications were canceled. Three exchange checks ran before a parent had finished writing its receipt. Jobs 7902861, 7903029 and 7903041 checked those same outputs again after the parent was available. Two purchase reports rejected missing orders in the first attempts at larger shards. The [preview report](../../../notes/1159_results.md) lists the affected jobs. Only complete reruns enter the results. Keep the failed attempts in accounting.

With the environment active, regenerate the interactive view and the three diagnostic receipts using the commands below. Use a fresh tag to avoid clashing with an earlier receipt. Only the HTML and the Markdown run index are refreshed in place. The deployment report requires a matching snapshot of the same completed panels.

```bash
python3 -B src/scorecard1163.py newtag
python3 -B src/schedule1163.py newtag
python3 -B src/deploy1160.py newtag
python3 -B src/report1164.py newtag
python3 -B src/report1165.py 7903581 newtag
python3 -B src/recovery1165.py newtag
python3 -B src/switch1162.py
python3 -B src/report1166.py
python3 -B src/table1166.py
sbatch --parsable --job-name=ax1163page --time=7 jobs/torchbig.sh src/check_reader1163.py
```

For WebShop run `python3 -B src/report1162.py 1162 report_o37_7903188.json` and likewise for `report_gr8_7903313.json` and `report_phi14_7903320.json`. Omit the save flag to check already preserved results. Recompute the 1159 contrasts with study number 1159 and the corresponding report filenames. The two studies use different third prompts. Compare arms within each study.

Each 1166 trajectory contains simulator state hashes, public command strings and model output IDs. It stores no oracle actions. The allocation can be reconstructed with the design function in stream1166.py. The saved mask fixes the 120 starts and only a digest for the 212 later scenarios. Use the original engine to reconstruct observations for future supervised data. Treat invalid actions in history separately from supervised targets. The first deployment logged here is a potential source of training data, so no later model trained on it may use this stream to establish independent transfer.

The [offline Qwen3-8B worker](../../../src/qwen_panel.py) is a preparation for a separate research environment. It expects staged local model files, a pinned revision and SHA-256 manifest, and the same ALFWorld assets. It requests the native chat template with thinking disabled. No run has established its numerical parity or task performance. It covers the ALFWorld fit, placement and exchange entry points only. A WebShop or AppWorld experiment would need its own validation.

## Staging notes

The pinned 1155 release is [AppWorld 0.1.3.post1](https://pypi.org/project/appworld/0.1.3.post1/). The package's standard download function received the byte-identical S3 bundle from a local cache. The app implementation and data were unpacked in job-local temporary storage. The package installed its small package tests under the default home cache. Follow the [authors' restrictions](https://github.com/StonyBrookNLP/appworld#no_entry_sign-agent-development-restrictions). Keep bundle contents private. The reference verifier is restricted to train and dev by the released implementation.

Gemma 4 12B IT uses the [published unified checkpoint](https://huggingface.co/google/gemma-4-12B-it) and isolated Transformers 5.15.0 and PEFT 0.19.1 wheels in .bench/ax1158/. Text only, thinking disabled, turn end 106, full logit softcap. CPU tokenization 7902296. The first GPU test 7902362 caught a 0.603 maximum logit mismatch when calling only the language submodule. The corrected test 7902454 used the full multimodal wrapper's decoder and achieved 0.0 maximum difference, then completed three gradient updates and generated eight valid command strings. No failed test contributes a task score. No remote model code or model service is used.
