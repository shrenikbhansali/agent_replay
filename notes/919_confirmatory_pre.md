# Study 919 — Locked Independent Confirmatory Validation on Two Untouched Reserves

**Preregistered & Locked:** 21 December 2026 (`~09:51 UTC`), strictly **BEFORE** opening, probing, decoding, or grading a single question from the untouched 2,307-request STE reserve or a single game from the untouched 352-game ALFWorld unseen-room transfer reserve.
**Scripts (frozen prior to run):** [confirm919_ste.py](../src/confirm919_ste.py) (preflight `7863725` PASSED across all 4 models including SentencePiece `zd`), [confirm919_alf.py](../src/confirm919_alf.py).

## 1. Purpose & Strict Confirmatory Discipline

All prior analyses (`709`–`918`) operated exclusively on development partitions of STE (`710`/`745`/`878`: 4,365 requests) and ALFWorld (`504` dev games in 55 familiar rooms). Study `919` opens **BOTH sealed reserves ONCE** in a single locked confirmatory evaluation using **100% frozen checkpoints** (zero new training, zero hyperparameter tuning, zero post-hoc method selection):

1. **Untouched Reserve 1 — STE (`n = 2,307` requests):** Exact remainder of the 6,672 filtered STE corpus after removing all 4,365 requests in `710`, `745`, and `878`. Zero key overlap and zero normalized-question overlap with every prior STE study. Covers **48 of 50 tools** with **natural uneven real-world demand** (`1` to `78` requests per tool, `2` tools absent), providing an organic out-of-distribution test of demand-invariant archive calibration (`arch_prior`) versus transductive uniform marginal matching (`batch_prior`).
2. **Untouched Reserve 2 — ALFWorld Room-Transfer Reserve (`n = 352` games in 10 completely unseen rooms):** Exact sealed `transfer` split of `timeline547.home.panels()`, strictly disjoint in BOTH game IDs and physical room layouts from all 55 development rooms (`bank`, `development`, `legacy`, `probe`), spanning all 6 task families with natural uneven counts (`19, 49, 61, 66, 74, 83`). Evaluated end-to-end in the **live ALFWorld PDDL simulator** (`lib.execute` + `sim.verify`).

## 2. Locked Panels & Frozen Checkpoints (Zero New Training)

### Panel 919-A: Cross-Scale & Cross-Family Generalization on 2,307 Untouched STE Reserve (`xfamily`, 2 displays)
Evaluates **56 frozen `refit747`/`863` stage-3 adapters** spanning **3 scales (1B, 7B, 13B)** and **2 independent model families (OLMo 2 BPE & Mistral/Zephyr 7B SentencePiece)**:
- `olmo1`: `A1` (list access) & `O1` (list order), 7 adapters (`X1..Y3, B`) each
- `olmo7`: `A1` & `O1`, 7 adapters each
- `olmo13`: `A1` & `O1`, 7 adapters each
- **`zd` (Zephyr 7B beta, Mistral-7B architecture + SentencePiece)**: `A1` & `O1`, 7 adapters each

### Panel 919-B: Full 4-Display (`D/F/R/L`) & Self-Training / Weight-Space Unification on 2,307 Untouched STE Reserve (`quad`, `olmo7`)
Evaluates **42 frozen `olmo7` adapters** (7 arms `X1..Y3, B` each) across all 4 displays (`D, F, R, L`):
- `834A` (list × examples, also Study `910` branch `0`)
- `842O` (order × examples)
- `910T2` (2-wave ordinary verified self-training)
- `910U2` (2-wave uniform-credit verified self-training)
- **`918_arch_head_2ep`** (our winning mechanistically-targeted tool-head-only weight-space calibration from Study `918` — evaluated directly via unconstrained `raw` greedy decoding for zero-overhead confirmation, AND via `arch_prior`!)
- **`918_arch_sft_2ep`** (unmasked full-call archive SFT ablation from Study `918` — directly tests our preregistered hypothesis that `arch_head_2ep` beats `arch_sft_2ep` on unseen novel calls and balanced `B_D` on untouched data!)

### Panel 919-C: Cross-Domain Unseen-Room Live Embodied Transfer on 352 Untouched ALFWorld Games (`A7`, 3 orders)
Evaluates frozen 7B `856` `A7` checkpoints across **all 3 curriculum orders (`1, 2, 3`) × 3 arms (`B, X, Y`) × all 5 transitions (`i = 1..5`) × 4 displays (`FD, FR, LD, LR`)**, executing every unique generated plan live in the ALFWorld simulator with independent `sim.verify` replay.

## 3. Locked Methods & Baselines

- **STE (`919-A`, `919-B`):** `raw` (unconstrained greedy), `raw_name` (determinism check, 100-sample audit `>=95%`), `blank` (Zhao et al. 2021 contextual calibration on `N/A`, `""`, `[MASK]`), `arch_mean` (archive log-mean centering), **`arch_prior` (OUR PRIMARY INFERENCE METHOD: zero-hyperparameter convex KL marginal matching on the agent's 100-record archive)**, `batch_prior` (transductive uniform marginal matching on the 2,307 reserve — expected to underperform `arch_prior` under natural uneven demand!), and `oracle_name` (ground-truth tool prefix ceiling). Plus zero-overhead unconstrained greedy **`918_arch_head_2ep`** vs **`918_arch_sft_2ep`** on `834A`.
- **ALFWorld (`919-C`):** `raw`, `raw_routine` (150-sample determinism audit), `blank`, **`arch_prior`**, `batch_prior`, and `oracle_routine`.

## 4. Preregistered Confirmatory Hypotheses & Primary Metrics

All STE metrics are strict `grade712` full exact-call accuracy (`joint`) reported under BOTH **equal-tool weighting** (primary, 10,000-draw release-stratified complete-pair & API bootstrap 95% CIs) AND **natural-traffic (request-weighted)** accuracy, plus `novel` unseen nonempty calls. ALFWorld metrics are live simulator completion (`win`) with 10,000-draw unseen-room cluster bootstrap CIs (10 unseen rooms).

1. **H1 (Cross-Scale & Cross-Family Generalization, `919-A`):** Across ALL FOUR models (`OLMo 1B, 7B, 13B` and `Zephyr 7B` Mistral) on both `A1` and `O1`, `raw` exhibits a positive familiarity gap (`>0`), and **`arch_prior` eliminates `>= 80%` of the exact-call gap** while raising conflicting-display and average (`XY_all`) exact-call accuracy and beating `blank`.
2. **H2 (Natural Uneven-Traffic Advantage over Transductive `batch_prior`, `919-A/B/C`):** Because BOTH untouched reserves have natural uneven skill demand (STE: 48/50 tools with counts `1..78`; ALFWorld: 6 families with counts `19..83`), **`arch_prior` outperforms transductive `batch_prior` on natural-traffic exact-call accuracy** across STE panels and matches/exceeds it on unseen-room ALFWorld live wins.
3. **H3 (4-Display & Self-Training Unification, `919-B`):** On the 2,307 untouched STE reserve: (a) `arch_prior` eliminates `>= 85%` of the `834A` and `842O` gaps and beats `T2 raw` unaided using zero retraining (`834A + arch_prior > 910T2 raw` on `XY_D`); (b) `910T2 + arch_prior` eliminates `T2`'s gap; (c) **`910U2 + arch_prior`** achieves the highest overall and unaided exact-call accuracy across all systems.
4. **H4 (Weight-Space Tool-Head Calibration Confirmation, `919-B`):** Under standard unconstrained greedy decoding (zero inference overhead) on the 2,307 untouched reserve, **`918_arch_head_2ep`** eliminates `>= 85%` of the `834A` gap AND outperforms unmasked **`918_arch_sft_2ep`** on unseen `novel` exact calls and balanced `B_D`.
5. **H5 (Cross-Domain Unseen-Room Live Embodied Recovery, `919-C`):** On 352 completely untouched unseen-room ALFWorld games (live simulator), `raw` exhibits a large positive win-rate gap (`> 12 pp`), and **`arch_prior` eliminates `>= 85%` of the live win-rate gap** across all 3 orders while beating `blank` and preserving balanced `B` completion.

## 5. Verification & Non-Leakage Safeguards
Every GPU job writes SHA-256-sealed artifacts verified by an independent `afterok` CPU job (`verify_raw`, `verify_cal`, `sim`) with 100-sample (STE) / 150-sample (ALFWorld) prefix-decoding determinism audits and `sim.verify` live replay verification. All confirmatory results will be reported completely regardless of outcome, including any null or negative sub-results.
