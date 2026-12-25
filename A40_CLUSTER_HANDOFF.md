# Cross-Cluster Handoff Guide (PACE ICE → A40 Cluster)

- **Repository:** `shrenikbhansali/agent_replay` (branch `main`)
- **Date:** 2026-12-25 UTC (PACE ICE `sched-ice-slurmctl` outage over Christmas Eve/Day)
- **Purpose:** Complete, self-contained technical handoff so a fresh Antigravity instance on an **NVIDIA A40 (48 GB)** cluster can clone the repo, set up models/datasets/environment cleanly, respect all scientific/provenance/privacy invariants, and immediately execute our **ACL Oral-level experimental program** ([ORAL_EXPERIMENTAL_PROGRAM.md](ORAL_EXPERIMENTAL_PROGRAM.md)) without duplicating ICE's completed or in-flight work.

---

## 1. Mandatory Reading Order (Read First Before Running Anything)

1. **`A40_CLUSTER_HANDOFF.md`** *(this document)* — environment, models, datasets, A40 constraints, runtimes, and non-overlapping execution plan.
2. **`ORAL_EXPERIMENTAL_PROGRAM.md`** — our full 10-wave, contingency-backed Oral research program (`E0.1`–`E9.2`) synthesizing both external review plans with `paper/v2` and our verified ledger.
3. **`RESULTS_LEDGER.md`** — complete verified quantitative ledger of every study completed through `5d3946e` (exact numbers, CIs, honest caveats, and 1-to-1 manuscript upgrade map).
4. **`paper/v2/README.md`** & **`paper/v2/evidence.json`** — Codex's v2 ACL manuscript (`cbb68a4`) built from `RESULTS_LEDGER.md` (currently ~3.5–4.0/5 on the ACL scale; our goal is an unmistakable 4.5–5.0/5 Oral).
5. **`reviews/SELECTION_RESEARCH_PLAN.md`** (**Plan A**) & **`reviews/SPOTLIGHT_RESEARCH_PLAN_C.md`** (**Plan C**) — the two full external review/research plans we are executing against.
6. **`ANTIGRAVITY_STATUS.md`** — operational history, failure lessons, and exact status of the ICE queue prior to the outage.

---

## 2. Hard Invariants & Governance (NEVER Violate)

1. **DO NOT edit `paper/**`** unless the user explicitly instructs you to revise the manuscript. Log all new verified experiments, numbers, analyses, negative results, and paper impacts in **`RESULTS_LEDGER.md`** (and operational logs in **`ANTIGRAVITY_STATUS.md`** or a clearly labeled A40 section within it).
2. **NEVER modify pinned ICE scripts (`src/*12*.py`, `src/bxproof.py`, `jobs/bx*.json`, or existing `results/program/12*/` files).** Existing ICE scripts check SHA-256 digests of source files and hard-assert `gpu == "h200"` or `"h100"`. Put all new A40/Oral-program code in **new files** (e.g., `src/tiebench/`, `src/exp13xx.py`, `jobs/a40_*.sh`, `jobs/a40_batch.py`) and write new outputs to **`results/program/13xx/`** (or `results/oral/<exp_id>/`) so zero ICE provenance hashes ever break.
3. **Qwen policy:** Qwen models (`Qwen3-8B`, `Qwen3-14B`, etc.) are **exclusively experimental subjects**, never research/writing assistants. (Verify local cluster rules before downloading/running if institutional restrictions apply.)
4. **Strict privacy & repo hygiene:**
   - **NEVER** commit raw benchmark text, prompts, generated SQL/code/solutions, trajectories, `.bench/`, `models/`, `runs/`, `logs/`, or model weights to GitHub.
   - Only commit code, plans, ledgers, job manifests, and **anonymized verified JSON summary cards** (counts, binary/float outcome matrices, hashes, CIs — never raw strings).
   - Always run a privacy assertion check + `git diff --cached --check` + `git status --porcelain -- paper/` before every commit. Note that `results/` is gitignored, so add verified anonymized JSONs with `git add -f`.
5. **Scientific rigor:** Keep locked pre-registered protocols (`prereg/<ID>.yaml` committed *before* confirmatory evaluation), paired seeds, cluster×seed 10,000-draw bootstraps, TOST equivalence tests for nulls, Holm multiplicity adjustment, and honest preservation of negative results & degenerate regimes.

---

## 3. Exact Snapshot of What Is Already Done vs. Waiting on ICE

### 3.1 Already 100% Verified, Ledgered & Pushed to `origin/main` (DO NOT REDO)
- **All 10/10 previously 1-seed/2-seed evidence keys in `paper/selection` upgraded to full 3 paired seeds** and already integrated into `paper/v2`:
  - `1219/all.json` (SQL paired 3-seed), `1220/all.json` (Math paired 3-seed, 8/8 sign reversals, `1,285/1` paired reversals in `1226/1220_all.json`).
  - `1223/triple.json` (Gemma 4 12B & Mistral Small 24B, 3 seeds, `position: True`).
  - `1238/all.json` (SQL DB-perturbation audit, 3 seeds, `passed: True`, `693/703` training ties survive).
  - `1232/all.json` (UltraFeedback H4 & PRM800K, 3 seeds, `passed: {h4: True, prm: True}`, 24/24 cells & 72/72 seeds positive).
  - `1234/all.json` (Gemma-pair prospective forecasts, 3 seeds, fixed MAE `1.29 pp`, executable MAE `1.67 pp`).
  - `1252/all{,_checked}.json` (Zero-overlap KaggleDBQA 185 + WikiSQL 1,536, 3 seeds, `504/6` reversals, locked MAE `0.538 pp` beating `zero`/`copy`/`constant`).
  - `1248/sql_all.json` & `1248/math_all.json` (SQL→Tools & Math→Tools on BFCL 600 + API-Bank 399, BOTH 3 seeds double-verified, `passed: True`, **`299/0`** combined reversals!).
  - `1237/sql_all.json` & `1237/math_all.json` (Single-pass `Logged`/`Mirror`/zero-cost `Redraw`, BOTH 3 seeds).
  - `1241/sql_all.json` (Hidden-proposal recovery, 3 seeds, `repair: True`) & `1249/sql_all.json` (Single-student 3-mode Latin square + validity router, 3 seeds, `passed: True`, `99.1–99.6%` fidelity).
- **Verified & pushed to `origin/main`, NOT yet in `paper/v2`:**
  - **Complete 6-study 3-seed withdrawal & cure arc (`1240/math_equal3`, `1245/math_equal3`, `1246/all`, `1250/all`, `1251/all`, `1247/math_all`):** Proves Qwen's `-75.3/-75.5 pp` unaided collapse (`73.2%/73.7%` verbatim echoes) is a one-way coupled token-0 echo basin (with OLMo vs. Qwen opposite-sign shifted-token double dissociation), and shifting just **`1/16` (`6.25%`)** loss mass to unaided examples produces **`0/6,957` echoes** and restores unaided accuracy `+70 pp` above linear interpolation with zero assisted loss.
  - **100% (`96/96`) unseen Study `1202` (`1202/{primary_unseen,unseen_base,unseen_swap,unseen_all}.json`, 108 verified runs):** Multi-turn ALFWorld Unseen (134) + WebShop Test (500), sealed `conjunction: True`, `consistent: False` (honest OLMo WebShop solo `D` caveat), `help/cue` drops Qwen below `base`, causal 53-action swap shifts cue-reliance `+23.5 pp`, and oracle `expert/cue` suffers `-12.2` to `-38.8 pp` withdrawal collapse rescued to `99.25%` ALFWorld / `42.40%` WebShop by `expert/none`.

### 3.2 Sitting Completed on ICE Disk (Wait for ICE to Finish These — Do NOT Redo on A40!)
When PACE ICE's `sched-ice-slurmctl` went down (`2026-12-24 18:07 UTC`), every running GPU job finished cleanly and wrote `complete.json` to ICE `/storage/ice1`:
- **`bx482` (`1247` SQL Seed 1):** 6/6 GPUs done (5/6 verified `0:0` already showing `+5.0` to `+9.1 pp` unaided SQL rescue with zero assisted loss); awaiting 1 CPU check + `bx-r47s1 → bx-bal47s1`.
- **`bx486`–`bx488` (`1244` RewardBench 768 + RewardBench 2 768 + Arena 55k 768+256):** 12/12 GPUs done (complete Seed 1 `base` + `H4` + `PRM` + partial Seed 2; preview shows `15/16` sign reversals under zero-shared-header `new` wording and sharp explicit ID `judge` dissociation); awaiting CPU verifiers + Seeds 2–3 on ICE H200s.
- **`bx489` (`1202` `alf/seen o37 S3`):** 6/6 GPUs done; awaiting CPU verifiers + remaining 24 `alf/seen` H100 runs on ICE.
- Note: `jobs/bx490.json` on ICE failed on its 1st `sbatch` due to the outage and was NEVER submitted (not committed).

**Takeaway for the A40 cluster:** Do **NOT** waste A40 hours re-running ICE's `12xx` studies (`1244`, `1247` SQL, `1202` `alf/seen`). Focus **100% of A40 compute** on the **brand-new ACL Oral experiments (`ORAL_EXPERIMENTAL_PROGRAM.md`, Waves 1–9)**!

---

## 4. Software Environment Setup on the A40 Cluster

### 4.1 Exact Reference Environment from ICE
- **Python:** `3.12.13`
- **Core packages on ICE (`specbench2` conda env):**
  - `torch==2.11.0` (CUDA), `transformers==5.5.0` *(note: older pinned ICE scripts used `.vendor/` with `transformers==4.57.6` and `peft==0.18.1`)*, `peft>=0.15.0` (`0.18.1`), `accelerate==1.13.0`, `datasets==3.4.1`, `safetensors==0.7.0`, `tokenizers==0.22.2`, `numpy==1.26.4`, `sympy==1.14.0`, `matplotlib==3.10.8`, `pyarrow`
- **Additional lightweight packages recommended for the new Oral-program waves (install in your A40 venv/conda):**
  - `scipy`, `statsmodels` (mixed-effects checks & TOST), `sqlglot` (SQL canonicalization & query-plan analysis), `ruff`, `bandit` (Wave 3 `E3.2` code hygiene/defensiveness), `bitsandbytes` (optional 8-bit AdamW if running 7B–8B full FT on 1× A40), `trl` (optional for DPO/GRPO, or implement clean standalone PyTorch DPO/GRPO for exact reproducibility & zero hidden defaults!), `huggingface_hub`.

### 4.2 Recommended Environment Variables (A40 48 GB)
```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="<cluster_scratch>/hf_cache"
```
*(After downloading models/datasets, you can set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` inside compute jobs if compute nodes lack internet access.)*

---

## 5. Exact Model Roster, Sources & A40 (48 GB) Fit Guide

Every model below is ungated or standard HF (check `HF_TOKEN` only if pulling gated models like `gemma-4-12B-it`). Download pinned revisions into `models/<key>` using `huggingface_hub.snapshot_download(repo_id=..., revision=..., local_dir=f"models/{key}")`.

### 5.1 Core Models (Exact Revisions Used on ICE)
| Local Key | HuggingFace Repo | Pinned Revision SHA | BF16 Weights | 1× A40 (48 GB) Suitability | Priority on A40 |
|---|---|---|---:|---|---|
| **`o37`** | `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` | ~14.5 GB | **EXCELLENT** (LoRA r8–128, DPO, STaR, GRPO w/ grad ckpt!) | **P0 — Download First** |
| **`qwen3`** | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | ~16.4 GB | **EXCELLENT** (LoRA r8–128, DPO, STaR, GRPO, Thinking Mode!) | **P0 — Download First** |
| **`zs`** | `HuggingFaceH4/mistral-7b-sft-beta` | `d7b9d226fb91df9de570ec0ee119f46e007f6142` | ~14.5 GB | **EXCELLENT** (Zero-training L3 Zephyr SFT baseline!) | **P0 — Download First** |
| **`zd`** | `HuggingFaceH4/zephyr-7b-beta` | `892b3d7a7b1cf10c7a701c60881cd93df615734c` | ~14.5 GB | **EXCELLENT** (Zero-training L3 H4 UltraFeedback model!) | **P0 — Download First** |
| **`olmo7s` / `7d` / `7`** | `allenai/OLMo-2-1124-7B-{SFT,DPO,Instruct}` | `1de02c01...` / `e34ea60a...` / `470b1fba...` | ~14.5 GB ea | **EXCELLENT** (Zero-training L3 SFT→DPO→RLVR probe!) | **P1 (Wave 1 L3)** |
| **`olmo1s` / `1d` / `1`** | `allenai/OLMo-2-0425-1B-{SFT,DPO,Instruct}` | `0d85a3d0...` / `c4b04859...` / `48d788ec...` | ~3.0 GB ea | **FAST** (1B scale-ladder anchor + fast debug!) | **P1 (Wave 1/5)** |
| **`gr8`** | `ibm-granite/granite-3.3-8b-instruct` | `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b` | ~16.3 GB | **EXCELLENT** (Non-proposer & Reserved Lockbox `H1` solver!) | **P1 (Wave 4/9)** |
| **`phi14`** | `microsoft/phi-4` | `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` | ~29.3 GB | **GOOD** (Inference & LoRA w/ grad ckpt + microbatch 1–2; Reserved `H1` solver!) | **P2 (Wave 4/9)** |
| **`q314`** | `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` | ~29.5 GB | **GOOD** (Inference & LoRA w/ grad ckpt + microbatch 1–2; 14B scale rung!) | **P2 (Wave 5)** |
| **`gemma412`** | `google/gemma-4-12B-it` | `43c9d014b231474fa7212dbb48a762566c2b255d` | ~24.5 GB | **GOOD** (Non-proposer & $K=4$ diverse solver pool!) | **P2 (Wave 4/5)** |
| **`olmo13`** (+`s`/`d`) | `allenai/OLMo-2-1124-13B-{SFT,DPO,Instruct}` | `b7ec47ed...` / `97a7f33f...` / `3a5c85ba...` | ~27.4 GB | **GOOD** (Inference / LoRA w/ grad ckpt; 13B scale rung!) | **P2 (Wave 5)** |
| **`ms24`** | `mistralai/Mistral-Small-24B-Instruct-2501` | `8f4e4ef338fcc155464a42e15580e27a3bc91dd9` | ~47.1 GB | **TIGHT on 1× A40** — needs **2× A40** (`device_map="auto"`/FSDP) or ICE H200 | **Wait / 2× A40** |
| **`o332`** | `allenai/Olmo-3.1-32B-Instruct` | `ac0587e4a7744a551c059d8cd17ba220bc940dae` | ~64.5 GB | **Does NOT fit 1× A40** — needs **2× A40** (LoRA/infer) or ICE H200 | **Wait / 2× A40** |

*(Full exact SHA-256 file manifests for every model above live in `env/<key>.json` inside this Git repo! Optional small Qwen3 scaling checkpoints `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B` also fly on 1× A40 for Wave 5.)*

### 5.2 A40 (48 GB) Memory & Training Engineering Rules
- **BF16 natively supported** (Ampere sm_86). Always use `torch.bfloat16` + FlashAttention-2 / PyTorch SDPA (`attn_implementation="sdpa"` or `"flash_attention_2"`).
- **LoRA training (7B–8B on 1× A40):** Enable `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`, microbatch `2–4`, gradient accumulation to match **exact effective batch size `8` examples per optimizer update** (our paired baseline schedule: LoRA `r=8, alpha=16, dropout=0`, attention + MLP projections, AdamW `wd=0.01`, `3%` warmup, peak LR `1e-4`, cosine to `1e-5`, grad clip `1.0`, unit loss mass per supervised response averaged over response tokens including EOS).
- **LoRA training (12B–14B on 1× A40):** Microbatch `1`, gradient accumulation `8`, gradient checkpointing ON, max sequence length `≤ 2,304` (fits comfortably in ~36–42 GB VRAM!).
- **Full-parameter FT (7B–8B — Wave 5 `E5.2`):** Full FP32 AdamW needs ~60–75 GB → run on **2× A40 with FSDP/DeepSpeed ZeRO-2**, OR test **paged 8-bit AdamW** (`bitsandbytes`) + grad checkpointing on **1× A40** (~38 GB VRAM), logging optimizer precision transparently!
- **GRPO / Online RLVR (7B–8B — Wave 6 `E6.3`):** Fits cleanly on **1× A40** if you roll out `G=8` completions per prompt in BF16 (`torch.no_grad()`), free KV cache, compute verifier rewards + group advantages on CPU, then run gradient-checkpointed microbatch-1 policy update (with optional reference-model KL via frozen base adapter disabled!).

---

## 6. Exact Dataset Roster & Download Sources

### 6.1 Pinned Datasets Already Referenced by `src/` (Exact Repos & Commits)
| Dataset | Exact Source & Pinned Revision | Existing Helper in Repo | Primary Use |
|---|---|---|---|
| **UltraFeedback (raw)** | `openbmb/UltraFeedback @ 40b436560ca83a8dba36114c22ab3c66e43f6d5e` | `src/releases1231.py` | `E1.2` model/length audit + `E1.4` real H4 `S-P` retraining! |
| **H4 UltraFeedback Binarized** | `HuggingFaceH4/ultrafeedback_binarized @ 3949bf5f8c17c394422ccfab0c31ea9c20bdeb85` | `src/releases1231.py` | `E1.2` + `E1.4` exact 61,113 aligned rows (17,372 ties)! |
| **PRM800K** | `openai/prm800k @ 7ecc794703b2877f63226f2477a49b34f9b25163` | `src/releases1231.py` | `E1.2` + `E3.2` math step-soundness |
| **RewardBench / RewardBench 2 / Arena 55k** | `allenai/reward-bench @ 168d848c...`, `allenai/reward-bench-2 @ 7ff08853...`, `lmarena-ai/arena-human-preference-55k @ 18c29834...` | `src/bench1244.py` (`fetch()`) | `E1.3` L3 Zephyr/OLMo probes + `E1.4` + `E6.4` Judges! |
| **HelpSteer2** | `nvidia/HelpSteer2` | *(HF `datasets`)* | `E1.2` tie audit + `E6.4` Judge training |
| **Spider** | `xlangai/spider` + SQLite DBs (`yale-lily.github.io/spider`); distilled test suites `github.com/taoyds/test-suite-sql-eval`; perturbations `github.com/awslabs/diagnostic-robustness-text-to-sql` (Dr.Spider) | `env/` + standard HF | `E2.3` (`C2`), `E2.5` (`D1`–`D4`), `E3.1`–`E3.2`, `E4.1`–`E4.2` |
| **BIRD** | Train: `birdsql/bird23-train-filtered @ 40684698...` + `CChurney/bird-train-databases @ b9d27ff9...`; Dev: `bird-bench.github.io` | `src/fetch462.py` | `E3.2` SQL latency + `E4.1` Competence Gate P2! |
| **GSM8K & SVAMP** | `openai/gsm8k @ 740312ad...`, `ChilleD/SVAMP @ 5e0bf1e5...` | `env/qa_gsm.json`, `env/qa_svamp.json` | `E3.1`, `E6.2` STaR, `E6.3` GRPO |
| **BFCL v4 & API-Bank** | `bfcl_eval-2026.3.23` wheel (`src/fetchbfcl.py`) & `liminghao1630/API-Bank @ 12e8158b...` (`src/static1248.py`) | `src/fetchbfcl.py`, `src/static1248.py` | `E2.2` (`T3` description-to-call synthesis) |
| **KaggleDBQA & WikiSQL** | `Chia-Hsuan-Lee/KaggleDBQA @ ab6325c9...` & `salesforce/WikiSQL @ cffb4230...` | `src/extract1252.py` | Reference fresh SQL benchmarks |

### 6.2 New Datasets to Fetch for the Oral Program (`ORAL_EXPERIMENTAL_PROGRAM.md`)
1. **`nvidia/OpenMathReasoning`** (split `genselect`, 565k rows) — Wave 1 `E1.2` (Plan A `A1`–`A3` public selection pipeline audit!). Also optionally `nvidia/OpenMath-Nemotron-7B` if the audit passes.
2. **`lupantech/PromptPG` (`TabMWP`)** — free-response numerical tabular math (`train`/`dev` for Wave 4 competence; **reserve `test` strictly untouched for Wave 9 Joint Holdout `H1`!**).
3. **`evalplus/evalplus` (HumanEval+ / MBPP+)** + **`codeparrot/apps` or `BAAI/TACO`** (Code training ties for Wave 3 `E3.2` defensiveness & Wave 4 `E4.1` Competence!) + **date-pinned `LiveCodeBench/LiveCodeBench`** (post-cutoff slice **strictly untouched for Wave 9 Lockbox `H1`!**).
4. **`HuggingFaceH4/MATH-500`** & **`DigitalLearningGmbH/MATH-lighteval`** (or `hendrycks/competition_math` train) + **`GSM-Symbolic` / `GSM-Plus`** (hard math pools for Wave 3 `S-P`, Wave 4 Competence, Wave 6 STaR/GRPO!).
5. **`ScalerLab/JudgeBench`** — Wave 6 `E6.4` Pairwise Judge evaluation!

---

## 7. How Jobs Were Launched on ICE & Empirically Measured Runtimes

### 7.1 ICE Launch Architecture (Reference Pattern to Replicate Cleanly on A40)
On ICE, every batch was defined in an immutable JSON manifest `jobs/bxNNN.json` of rows `[label, gpu, gpu_mins, fit_argv, cpu_mins, check_argv]` and launched via `jobs/checkin1.py`, which:
1. Logged exact submitted commands, script hashes, and job IDs to `logs/checkin1/<tag>/receipts.jsonl`.
2. Submitted each GPU training+eval job (`jobs/run.sh`, 1 GPU, 64 GB RAM) and chained an **independent CPU verification/grading job** (`jobs/torchbig.sh`, `--dependency=afterok:<gpu_job>`, 32 GB RAM) that verified `complete.json` digests, independently re-graded outputs, and wrote `checked.json`.
3. Only after every run had `checked.json` did a CPU report script aggregate into anonymized `results/program/<study>/*.json` with a second independent verification script (`stats*.py` / `contrast*.py`).

**Adapting to the A40 cluster (local GPUs, no Slurm):**
- Inspect the local GPUs first (`nvidia-smi`, CPU cores, RAM, disk space, network access).
- Create **new** A40 launch scripts (`jobs/a40_run.sh`, `jobs/a40_runner.py`) that assign GPUs cleanly via `CUDA_VISIBLE_DEVICES=<id>` and preserve the exact same **two-stage provenance contract** (immutable JSON manifest → GPU run writing `complete.json` → independent CPU verifier process writing `checked.json` → anonymized summary report), logging `device: "NVIDIA A40"` cleanly without colliding with ICE's pinned `bxproof` H200 checks.
- **Multi-cluster Git coordination:** Pull before pushing and **push to `origin/main` after EVERY completed & verified experiment** (`git pull --rebase origin main` → privacy & `paper/` check → commit → `git push origin main`) so our PACE ICE agent can seamlessly pick up where you are and coordinate H100/H200 waves the moment ICE Slurm recovers!

### 7.2 Measured ICE H100/H200 Runtimes & Calibrated A40 (48 GB) Estimates
Empirical wall-clock durations measured directly from our ICE logs (`logs/checkin1/bx440`–`bx487`), with expected single-A40 (48 GB, BF16 + grad ckpt) wall-clock estimates (**rule of thumb:** A40 48 GB runs ~`2.5–3.5×` H200 wall-clock and ~`1.8–2.5×` H100 wall-clock for 7B–8B workloads):

| Study Type (7B–8B LoRA, `o37`/`qwen3`) | ICE Measured GPU Time | ICE CPU Check | Est. 1× A40 (48 GB) Time |
|---|---:|---:|---:|
| **Zero-training inference/scoring only (`1244` `raw base`, 2,560 × 12 fwd passes)** | `24–25 min` (H200) | `1–2 min` | **`~60–75 min`** |
| **Short eval only (`1252` KaggleDBQA+WikiSQL, 1,721 × 2 gen)** | `7–16 min` (H200) | `2–3 min` | **`~20–45 min`** |
| **Tool-calling eval (`1248` BFCL 600 + API-Bank 399)** | `11–38 min` (H200) | `0.5–1.5 min` | **`~30–95 min`** |
| **Preference fit + scoring (`1232` H4/PRM, 512 steps + 6 evals)** | `21–27 min` (H200) | `3–4 min` | **`~60–80 min`** |
| **Preference fit + `1244` 2,560×12 scoring (H4/PRM)** | `31–45 min` (H200) | `1–2 min` | **`~90–130 min`** |
| **Single-pass SQL/Math SFT + eval (`1237`: 185 SQL / 90 Math steps)** | `32–47 min` (H200) | `3–7 min` | **`~90–140 min`** |
| **Paired Math SFT + 4-domain eval (`1220`: 360 steps)** | `40–62 min` (H200) | `3–5 min` | **`~2.0–3.0 hr`** |
| **Paired SQL/Math `1/16`-mix (`1247`: 741 SQL / 360 Math steps, 16 seq/step)** | `48–95 min` (H200) | `1–8 min` | **`~2.5–4.5 hr`** |
| **3-mode Latin square SQL (`1249`: 512 steps × 18 seq/step + 12 splits)** | `90–129 min` (H200) | `9–12 min` | **`~4.0–6.0 hr`** |
| **Multi-turn interactive (`1202` ALFWorld 134 / WebShop 500)** | `14–21m` / `31–39m` (H100) | `8–17 min` | **`~30–50m` / `~65–95m`** |
| **NEW: Real H4 UltraFeedback `S-P` SFT (61k rows, 1 epoch, 7B–8B LoRA)** | *(new)* | — | **`~2.5–4.0 hr`** |
| **NEW: `C2` 8-slot conditional rule (703 ties, 7B–8B LoRA)** | *(new)* | — | **`~2.0–3.0 hr`** |
| **NEW: `E6.3` GRPO RLVR (150–250 RL steps, `G=8`, 7B–8B LoRA)** | *(new)* | — | **`~4.0–7.0 hr`** |

---

## 8. Recommended Immediate Execution Order on the A40 Cluster

Execute strictly in waves with explicit go/no-go gates from [ORAL_EXPERIMENTAL_PROGRAM.md](ORAL_EXPERIMENTAL_PROGRAM.md) (assume not every first attempt is positive; iterate methods on dev splits before touching lockbox `H1`!):

1. **Setup & Sanity (First 1–2 Hours):**
   - Inspect cluster hardware (`nvidia-smi`, Slurm/local GPUs, scratch disk, network).
   - Build clean Python 3.12 env + download **P0 models** (`o37`, `qwen3`, `zs`, `zd`) + fetch `UltraFeedback`/`H4`/`PRM800K` (`src/releases1231.py`), `RewardBench`/`RewardBench 2`/`Arena 55k` (`src/bench1244.py`), `HelpSteer2`, `Spider`/`BIRD`, `GSM8K`/`MATH`, and `OpenMathReasoning/genselect`.
   - Implement clean v3 harness (`src/tiebench/`) with automated token-level **Causal Contract Certificate** (`E0.3`, Plan A `R2`–`R3`) and CPU unit tests.
2. **Wave 1 — Instant Oral Wins (CPU + Fast 1× A40 Inference — Day 1):**
   - **`E1.1` + `E1.2`:** Static code audit of 10+ public RL/SFT/judge repos + dataset audit of `UltraFeedback` (**does list index correlate with source model identity or length?!**), `HelpSteer2`, `PRM800K`, `APPS`, and **`OpenMathReasoning/genselect` (`A1`–`A3`)**!
   - **`E1.3` Zero-Training L3 Probes:** Commit predictions from `E1.2` *before* evaluating **`zs` (`mistral-7b-sft-beta`) vs. `zd` (`zephyr-7b-beta`)** AND **`OLMo 2` (`7s`→`7d`→`7`)** on matched equal-quality tie probes (`RewardBench 2`, `Arena 55k` tied votes)!
   - **`E4.3` `TieAudit`:** Build and unit-test `src/tie_audit.py` (per-feature $\hat{\kappa}_{\text{tie}}$, $\hat{\alpha}$, 2-way interaction scanner, permutation $p$-values).
3. **Wave 2 & Wave 3 — Shattering the "Position-Only / Copying-Only / S-D-Only" Box (Days 1–3, Perfect 1× A40 7B–8B Fits!):**
   - **`E1.4` Real H4 UltraFeedback Prompt-Only (`S-P`) Retraining:** Train `o37` & `qwen3` (3 paired seeds, SFT + DPO) on exact H4 `first-max` vs `last-max` vs `random-max` (`17,372` flipped targets, ZERO candidates shown!).
   - **`E2.1` (`T2`) Non-Copying Transformed-Output Task:** Build 6 deterministic operation families (4 dev + 2 unseen holdout, dual reference verifiers) where literal copying scores `0%`!
   - **`E2.3` (`C2`) Marginal-Balance-Invisible Conditional Rule:** 8-slot exact parity blocks (global position rate = `50.0%`!) on `o37` & `qwen3`.
   - **`E2.4` + `E2.5`:** 3-seed non-position features (`source`, `length`, `style`, `Position × Source`) + weak-dose sweep (`p = 0.45 vs 0.55`, matched-signal $(\tau, \kappa)$ grid).
   - **`E3.1` + `E3.2`:** Matched-control prompt-only RFT (`S-P`: shortest vs longest, max vs min logprob) + **Verifier-Invisible Properties** (SQL query latency/cost, Code `ruff`/`bandit` defensiveness, Math PRM step-soundness!).
4. **Wave 4 & Wave 6 — Competence Gate P2, 6-Method Remedy Tournament, & Algorithms Beyond SFT (Days 3–6 on A40s!):**
   - **`E4.1` Competence Search (Gate G2 / P2):** Iterate on dev splits across SQL (`BIRD`), Code (`APPS`/`MBPP+`), and Math (`TabMWP`/`MATH`) with diverse $K=4$ pools (`o37`, `qwen3`, `gemma412`, `phi14`) + repair supervision until trained aggregators beat best single solver, `base`, AND oracle-free fallback by $\ge +1\text{ pp}$!
   - **`E4.2` 6-Method Remedy Tournament:** Compete `REDRAW`, `REDRAW-Mix`, `SetMLE` ($\gamma \in \{0,1\}$), **`Prior-SetMLE` / `Sym-SetMLE`**, **`VerAux` / `Verify-Then-Answer + Repair`**, `SymKL`, and `SwapAug` head-to-head against the 4-part C8 Oral victory bar!
   - **`E6.1` DPO**, **`E6.2` 5-Round Iterated STaR/ReST-EM**, **`E6.3` SFT → GRPO RLVR (Clean vs. Reward-Shaped)**, and **`E6.4` Pairwise Judges** (`RewardBench 2` + `JudgeBench`)!
   - **`E7.1`–`E7.3`:** Unified discrimination law $\Delta_i \approx \beta(\kappa, n_{\text{tie}})(1 - \delta_i)$, training dynamics (`5%→100%`), and $\ge 20$-cell zero-refit $\lambda$ forecasting!
5. **Wave 5 & Wave 9 — Scale & Sealed Lockbox (Coordinate With ICE H200s Once Back Online, or 2× A40):**
   - `1B → 7B/8B → 13B/14B` fits on 1× A40; `24B`/`32B` (`ms24`, `o332`) and 7B–8B Full BF16 FT run on 2× A40 (FSDP) or ICE H200s once ICE returns.
   - Touch the **Sealed Joint Holdout Lockbox (`E9.1`: `Phi-4 14B` + `Granite 3.3 8B` on untouched `TabMWP` test + post-cutoff `LiveCodeBench` + unseen `T2` families)** **ONLY ONCE** after all dev decisions and predictions are committed to Git!

---

## 9. Copy-Paste Kickoff Prompt for Antigravity on the A40 Cluster

> ```text
> You are taking over autonomous execution of our ACL Oral / Best-Paper experimental campaign on this local NVIDIA A40 GPU machine (while our primary PACE ICE H100/H200 cluster is in a holiday Slurm outage).
>
> FIRST, read these files IN FULL in exact order:
> 1. A40_CLUSTER_HANDOFF.md
> 2. ORAL_EXPERIMENTAL_PROGRAM.md
> 3. RESULTS_LEDGER.md
> 4. paper/v2/README.md (and inspect paper/v2/evidence.json)
> 5. reviews/SELECTION_RESEARCH_PLAN.md and reviews/SPOTLIGHT_RESEARCH_PLAN_C.md
>
> Hard constraints — obey strictly:
> - DO NOT modify paper/** at all unless I explicitly ask. Keep all verified new results, exact CIs, negative results, scientific interpretations, and paper impacts continuously ledgered in RESULTS_LEDGER.md (and operational logs in ANTIGRAVITY_STATUS.md).
> - NEVER edit pinned ICE scripts (src/*12*.py, src/bxproof.py, jobs/bx*.json) or historical results/program/12*/ files. Build clean new v3 modules (src/tiebench/, src/exp13xx.py, jobs/a40_*) using local GPUs via CUDA_VISIBLE_DEVICES while preserving the same two-stage provenance, verification, and privacy discipline.
> - NEVER commit raw benchmark text, student responses, prompts, .bench/, models/, runs/, logs/, or weights to GitHub. Always privacy-check and verify paper/ is untouched before committing.
> - PUSH TO GITHUB AFTER EVERY COMPLETED EXPERIMENT (run `git pull --rebase origin main` first, update RESULTS_LEDGER.md & ANTIGRAVITY_STATUS.md with the verified artifact, then commit & `git push origin main`). Our PACE ICE agent is polling every 3 hours and will pull your commits and resume coordinated H100/H200 execution as soon as ICE Slurm comes back online!
> - Qwen models are strictly experimental subjects, never assistants for research or writing.
> - Do NOT duplicate experiments already verified in RESULTS_LEDGER.md or already finished on ICE disk (1244, 1247 SQL Seed 1, 1202 alf/seen) — focus 100% of these local A40 GPUs on the NEW Oral-program waves in ORAL_EXPERIMENTAL_PROGRAM.md!
> - Assume not every first attempt will yield a positive result: run crisp diagnostics, iterate methods on dev splits (especially for Competence Gate P2 and the 6-method Remedy Tournament Prior-SetMLE / VerAux / SymKL), preserve honest negative results & equivalence tests, and NEVER touch sealed lockbox sets (TabMWP test, post-cutoff LiveCodeBench, unseen T2 families) until dev decisions and predictions are committed to Git.
>
> Begin immediately by:
> 1. Inspecting this machine's local GPUs (nvidia-smi), CPU/RAM, disk space, Python/CUDA stack, and network access.
> 2. Setting up the Python environment and downloading the P0 models (o37, qwen3, zs, zd) and datasets listed in A40_CLUSTER_HANDOFF.md.
> 3. Executing Wave 1 (E1.1–E1.3 public code/dataset audits + zero-training L3 Zephyr/OLMo 2 probes) and preparing Wave 2–3 (E1.4 real H4 S-P retraining, E2.1 T2 non-copying task, E2.3 C2 invisible conditional rule, E3.1–E3.2 S-P RFT & verifier-invisible properties) immediately across the local A40s, pushing to origin/main after every single completed & verified experiment.
> ```
