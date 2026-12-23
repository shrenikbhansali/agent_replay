# Check-in 1 Experimental Campaign — Live Progress Ledger

Started: `2026-12-22 06:39 UTC` · Last updated: `2026-12-22 09:32 UTC` (**100.0% COMPLETE**)
Handoff: [AGY_CHECKIN1.md](AGY_CHECKIN1.md) · Synthesis: [CHECKIN1_SYNTHESIS.md](CHECKIN1_SYNTHESIS.md) · **Definitive Results:** [CHECKIN1_RESULTS.md](CHECKIN1_RESULTS.md)

## Cluster, Compute & Storage Snapshot (`2026-12-22 09:32 UTC`)
- **Slurm Tally (`p201`–`p225`):**
  - **99 / 99 planned Check-in 1 GPU jobs COMPLETED** + **99 / 99 paired CPU verifiers COMPLETED** (+ standalone CPU verifiers `c924-vb/HGS/SHG`, `920`, `923`, `925a/926a`, `933`, `930 7s2 X1`). **0 running / 0 pending** across `p201`–`p225`.
  - **23 earlier GPU attempts (`11 FAILED`, `12 TIMEOUT`):** 100% diagnosed, fixed, and re-run cleanly.
- **Recorded Check-in 1 Elapsed GPU-Hours (`p201`–`p225`):** **`38.2450` GPU-hours** (separate from frozen historical `644.7806` GPU-h ledger and Codex's `cx*` wave).
- **Storage (`pace-quota`):** Scratch `666.0 / 1,024.0 GB` (65.0%), `876,514 / 1,000,000` files (87.7%). Home untouched (`28.1 / 30.0 GB`).
- **Protected reserves untouched:** `878` assessment split, Study `919` (`2,307` STE & `352` ALFWorld), Study `265` held-out xLAM splits, `paper/replay/`.

---

## Certified Study Matrix (`2026-12-22 08:46 UTC`)

| Study | Status | Certified / Planned | Headline Verified Result | Record |
|---|---|---:|---|---|
| **920** | **100% Certified** | `3 / 3` | GPU direct prefix-routing `100.0%` (1B) / `99.61%` (7B), repeat `100%`; exposed 83% empty-`{}` artifact in old STE `U2` gain (`+10.41 pp` empty vs flat non-empty); EnterpriseOps-Gym infeasible (89k/Docker). | [notes/920_results.md](notes/920_results.md) |
| **921 Parents** | **100% Certified** | `12 / 12` | `1B B×3` + `7B B/X1/Y1×3`, all 12 distinct SHA-256 digests verified. | `results/program/921/parents/` |
| **921 STE 1-Attempt** | **100% Certified** | `5 / 5` | **3/3 balanced policy reversal:** `stream_T` gains `+2.00 pp` aided `L` while crashing `−4.54 pp` unaided `D` (`L→D −6.46 pp`); `stream_U` wins **5/5** over `stream_T` (`+6.02 pp`) & `stream_fresh` (`+4.30 pp`). | [notes/921_922_ste_results.md](notes/921_922_ste_results.md) |
| **921 STE Factorial** | **100% Certified** | `8 / 8` | `aligned T−I` scales with movable mass: `7B B` `+0.37 pp` (null, `6%` mov), `1B B` `+4.12 pp` (`12%` mov, 3/3), `7B X1/Y1` `+9.06 pp` (`19%` mov, 2/2). | [notes/921_922_ste_results.md](notes/921_922_ste_results.md) |
| **921/922 APIGen** | **100% Certified** | `10 / 10` | **ZERO `{}` calls:** direct GPU `U2` strictly-novel `D` execution gain **`+9.88 pp` (7B, 5/5, `sel=0.00`)** & **`+17.78 pp` (1B, 5/5)** (`100%` of gain), beating `T2` on **10/10** (`+4.32/+9.57 pp`). | [notes/921_apigen_results.md](notes/921_apigen_results.md) |
| **923 Public Lineages** | **100% Certified** | `11 / 11` | `Arch-PMD` lifts raw `+7.3..+69.8 pp`; `7B SFT→DPO` adds `+15.10 pp` excess order gap (`13B` flat); `Parent-PMD + Paired-Graph` wins **9/9** real transitions at 50% coverage (`+0.9..+17.6 pp`). | [notes/923_results.md](notes/923_results.md) |
| **924 Live ALFWorld** | **100% Certified** | `18/18` rollouts, `6/6` branches | Retries lift wins `+2.99 pp` (`red_r2 +2.75`) at `+3.6` steps / `+3,517` tok, yet **81% of display gap persists (`+2.92→+2.36 pp`)**. Single first-divergent action (`D vs F`, `n=484`): **3/3 orders show exact sign-reversing collapse (`GSH +18.40`, `HGS +7.60`, `SHG +3.75 pp`; mean `+9.92 pp`, `−5.6` steps, `−5,233` tok)**. | [notes/924_results.md](notes/924_results.md) |
| **925a & 926a** | **100% Certified** | `2 / 2` | Hard-neg `96.6–97.4%`; `Arch-PMD + CalEM` `87.9 vs 40.8%` `Batch-PMD` under skew; `Paired-Graph` `+9.69/+11.29 pp` at `cov50`. | [notes/925a_926a_results.md](notes/925a_926a_results.md) |
| **925b Dose Curve** | **100% Certified** | `42 / 42` | **ALL 5/5 locked 7B prospective gates PASSED!** $\operatorname{atanh}(r)$ beats linear (`R²=0.990` 1B, `0.985/0.979/0.966` 7B); zero-shot `1B→7B` greedy gap `R²=0.864, MAE=0.92 pp`; `rev0.75` flips negative (recency dominance). | [notes/925b_7b_prospective_results.md](notes/925b_7b_prospective_results.md) |
| **927 Memory × Weights** | **100% Certified** | `4 / 4` | `M_noisy` degrades `R/L` (`−1.6..−6.5 pp`); `M_fresh` alone widens `L→D`; **`WSDf_Mfresh` hits `86.13%` (7B) / `82.62%` (1B) unaided `D`** (`+6.44/+18.75 pp` over `WTf_Mfresh`), erases cliff, **`0.0 pp` drop when fresh memory is removed**. | [notes/927_results.md](notes/927_results.md) |
| **928 & 932 Regimes** | **100% Certified** | `5 / 5` | **`SD_LD` (`384` calls) beats `SFT_T` (`+10.78 pp`, 5/5) & `RL_GRPO` (`+12.19 pp`, 5/5, 8× cheaper)**, and **strictly beats Frozen Best-of-16 on 3/5 runs (`+5.86..+10.94 pp`)** (ties/matches 2/5). | [notes/928_932_results.md](notes/928_932_results.md) |
| **929 Capacity Law** | **100% Certified** | `10 / 10` | Not a LoRA artifact (`full_2e5 +5.73 pp / 0.49 nats`, `full_5e5 +4.00 pp / 0.28`), monotonic capacity law (`full < lora64 < lora8`), `Arch-PMD` collapses all 5. | [notes/929_results.md](notes/929_results.md) |
| **930 Lexical Binding** | **100% Certified** | `6 / 6` | `alias_pure` erases prior (`+0.201/+0.155/+0.154 → +0.001/−0.028/−0.004 nats`) across 3/3 pairs (2×7B + 1×1B); free gen reverts to old names `37.5–77.2%`. | [notes/930_results.md](notes/930_results.md) |
| **933 Targeted Budget** | **100% Certified** | `2 / 2` | Zero-label `|u_arch|` achieves **`1.84×` (1B) / `2.16×` (7B)** random conflict savings at 20% budget (`69–72%` oracle). | [notes/933_results.md](notes/933_results.md) |
| **935 ToolACE Unseen** | **100% Certified** | `11 / 11` | Neutral aliasing lifts **8/8 capable 7B/13B models `+3.1..+19.9 pp`** (`92.6–96.9%` cand) & native on **10/11** (`zd +27.7 pp`); 1B shows primacy cliff (`+9..+26 pp`) & cand aliasing drop. | [notes/935_toolace_results.md](notes/935_toolace_results.md) |
| **936 Fresh Lock** | **Proposed** | `1 / 1` | Fresh untouched confirmation cohorts (`1,487` ToolACE, `23` APIGen tools, `UserToolBench`) & Holm-controlled lock proposal ready for Codex review. | [notes/936_fresh_lock_proposal.md](notes/936_fresh_lock_proposal.md) |

---

## Completion Status (`09:32 UTC`)
All Check-in 1 batches (`p201`–`p225`) are **100% completed and independently verified** (`99/99` GPU + `99/99` CPU verifiers, `0` running/pending). Codex's subsequent `cx*` campaign runs independently in Slurm.
