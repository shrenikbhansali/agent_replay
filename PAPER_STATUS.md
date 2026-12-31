# Paper status

**31 December 2026 · Current Paper 1 submission choice** · [One Token of Training Credit Can Decide When a Model Copies the Wrong Program](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/paper/extensions/training.pdf). [Decision, replacement criteria and reviews](paper/safe-submission/README.md) · [Latest experimental evidence](reviews/v4/inheritance/README.md)

## Earlier papers and campaign briefs

> **Earlier lead, 24 December 2026 UTC.** [What Do Agents Learn When Both Answers Are Correct?](paper/selection/selection.pdf) · [Results and judgment](directions/assisted-practice/WAVE7.md) · [Antigravity takeover and full campaign summary](ANTIGRAVITY_START_HERE.md). The earlier briefs below describe previous drafts.

> **24 December update.** [Working paper on learning from advice](paper/assistance/assistance.pdf) · [Code and evidence](paper/assistance/README.md). The [current campaign](directions/assisted-practice/WAVE5.md) tests how actions paired with recommendations in successful experience change an agent's future choices. It spans ALFWorld, WebShop, ScienceWorld, AppWorld, Spider, BIRD, GSM8K and SVAMP, with OLMo and Qwen as primary learners. The [leading experiment](notes/1212_two.md) tests whether two equally successful sources can acquire different influence. [Interactive evaluation](notes/1202_design.md) and [program evaluation](notes/1209_pre.md) have separate prospective tests. The completed work and historical compute figures below refer to the original paper only.

## Archived Study 919 brief

Internal research brief · 21 December 2026, 14:00 UTC · [Spotlight Manuscript (8-page body, 40 pp total)](paper/replay/replay.pdf) · [Confirmatory Report (Study 919)](notes/919_confirmatory_results.md) · [Experiment register](CAMPAIGN.md) · [Benchmark & literature audit](BENCHMARK_AUDIT.md) · [Cleanup ledger](notes/CLEANUP_LEDGER.md)

> **Campaign status: COMPLETE & CONFIRMED (5/5 locked hypotheses passed; `644.78 / 764.0 GPU-h`; 0 jobs queued).**
> Both completely untouched evaluation reserves—**2,307 disjoint STE requests** (48 active tools with natural uneven demand 1–78; 616 novel nonempty calls; OLMo 2 1B/7B/13B + Mistral-family Zephyr 7B) and **352 ALFWorld household games in 10 completely unseen physical rooms** (10,249 live double-verified simulator trajectories across 3 curriculum orders)—were opened **once** with frozen checkpoints and zero tuning under locked preregistration ([919_confirmatory_pre.md](notes/919_confirmatory_pre.md)). Every preregistered hypothesis (H1–H5) passed cleanly. The full spotlight manuscript ([paper/replay/replay.pdf](paper/replay/replay.pdf)) compiles with zero LaTeX warnings or overfull boxes, fits an exact 8.00-page main body (`Limitations` on page 9), and has all 178 data/figure/table artifacts SHA-256 tracked in [figures/data_hashes.json](paper/replay/figures/data_hashes.json).

---

## Core Thesis & Scientific Arc

Continual agents rehearse past successes alongside changing external assistance (tool lists, prompt orderings, retrieved demonstrations). We establish a four-part causal, mechanistic, algorithmic, and confirmatory story:

1. **Discovery — Matched-batch replay aid pairing induces massive, hidden display dependence ([835](notes/835_results.md), [843](notes/843_results.md), [859](notes/859_results.md), [910](notes/910_results.md)).**
   Holding per-update requests, targets, and marginal counts of every aid fixed while changing only *which* presentations co-occur creates a **+26.91 pp** unaided STE exact-call gap (`53.99%` vs. `27.08%`) that **reverses** under list-only deployment (`37.09%` vs. `49.94%`) and is completely invisible at `50.00%` under full assistance (**+9.98 pp** at 7B, **+11.00 pp** at 1B across all 4 displays). Token-preserving list-order pairing alone induces **+3.98 / +6.51 pp** gaps, and live ALFWorld household execution exhibits **+20.81 / +21.90 pp** game-completion gaps across three curricula. In verified self-training ([910](notes/910_results.md)), most single-display gain comes from making already-reachable skills reliably accessible across displays rather than acquiring new skills.

   | Replay of the same record (7B STE dev, `835`) | No help (`D`) | List only (`F`) | Examples only (`R`) | Both (`L`) |
   |---|---:|---:|---:|---:|
   | Both sources on one presentation, neither on the other | **53.99%** | 37.09% | 50.93% | 50.00% |
   | List on one presentation, examples on the other | **27.08%** | 49.94% | 51.10% | 50.00% |

2. **Causal & Additive-Prior Mechanism ([846–847 & 899](notes/899_results.md), [915](notes/915_results.md), [828](notes/828_results.md)).**
   * **Strictly API-local causality (`847`):** Flipping the replay display pairing of a *single* earlier API shifts that API's own exact-call accuracy by **+7.35 pp** `[+4.39, +10.60]` at 7B and **+7.64 pp** `[+4.60, +10.98]` at 1B (`+22.64` / `+17.06 pp` unaided), while off-diagonal spillover onto the other 36 earlier APIs and 13 new arrivals is **`<=0.10 pp`** (76×–180× smaller). Sham controls produce identically `0.00` changed outputs.
   * **Pre-training gradient forecast (`899`):** Normalized signed interaction-gradient cosine (`interaction_cos`) computed *before* stage-3 training forecasts per-API vulnerability after 78 AdamW steps (**Spearman $\rho = +0.554$ `[+0.279, +0.753]` at 7B; $\rho = +0.435$ `[+0.104, +0.703]` at 1B**), decisively beating unsigned similarity (`+0.176`/`+0.001`) and gradient magnitude (`+0.064`/`−0.102`). *Honest caveat:* simple retrieval hit count (`hits`) achieves a comparable/slightly higher correlation ($\rho = +0.661$/$+0.581$; paired difference CI spans zero).
   * **Prior-vs.-discrimination separation (`915`, `917`):** Pairwise request discrimination (invariant to additive skill offsets) stays **99.65–99.87%** intact across familiar and conflicting displays (loss contrast $\le 0.002$ nats). Additive display-conditioned skill offsets explain **87.1–88.5%** of interaction log-score variance on STE list and **83.6–99.7%** on ALFWorld unaided routines, while conditional argument accuracy (`P(joint | method_ok)`) and ALFWorld `item`/`place` slots remain intact. Credit-exchange transfer between procedure-first and procedure-last formats (`828`: **+12.66 pp** `[11.31, 14.03]`) confirms the offset operates on semantic skill identity, not just output position 0.

3. **Zero-New-Data Remedies & Self-Training Unification ([916](notes/916_results.md), [917](notes/917_results.md), [918](notes/918_results.md)).**
   Because the corruption is an additive display-conditioned skill prior while discriminative and argument competence stay intact, two complementary zero-new-data fixes—using **only the agent's own balanced replay archive** (`100` records on STE; `40–60` on ALFWorld)—eliminate the gap cleanly:
   * **Inference-time `Arch-PMD` (`arch_prior`, Studies `916` & `917`):** Solves a strictly convex, zero-hyperparameter KL marginal-matching dual on the frozen model's skill-name log-probabilities over its own balanced archive, subtracts the learned display prior at inference, and decodes arguments greedily from the rescued skill prefix.
     * Eliminates **91.8–100%** of STE exact-call gaps across all 4 dev panels (`7B A: +9.98 → +0.82 pp`, `7B O: +3.98 → −0.62 pp`, `1B A: +11.00 → +0.51 pp`, `1B O: +6.51 → +0.85 pp`) and **94.1–100%** of live ALFWorld embodied game gaps (`7B: +20.81 → −0.14 pp`, conflicting wins `52.20 → 70.91%`; `1B: +21.90 → +1.29 pp`, `45.41 → 61.68%`).
     * **Beats contextual calibration (`blank`, Zhao et al. 2021)** everywhere—especially on order-only displays where content-free prompts carry almost no order signal (`cos = 0.765` vs `0.092` on `7B O`).
     * **Traffic-skew invariance:** Remains structurally invariant under Zipfian (`87.94%`) and single-cohort bursty (`87.19%`) traffic where transductive `batch_prior` (`57.60%` / `51.84%`) and streaming `online_sgd` (`59.32%` / `71.58%`) collapse by 20–40 pp.
     * **Unifies Study `910` self-training (`916d`, `n = 460`):** Zero-retraining `0 + Arch-PMD` (`53.12%` unaided) surpasses two full waves of ordinary verified self-training (`T2 raw` `50.25%` unaided); stacking on balanced self-training (`U2 + Arch-PMD`) reaches **58.49%** all / **58.22%** unaided (`+13.11 pp` over `0 raw` unaided).
   * **Zero-inference-overhead weight-space `Arch-Head` (`arch_head_2ep`, Study `918`):** Runs **50 balanced LoRA steps (~35 s on 1 H100)** on the same 100-record archive with loss masked strictly to skill-name prefix tokens. Under ordinary unconstrained greedy decoding (`0` inference overhead), it eliminates **100%** of the dev gap (`+9.98 → −0.00 pp` on `ste834`, `+9.51 → −0.52 pp` on `ste878`), while outperforming unmasked full-call archive SFT (`arch_sft_2ep`) by **+3.01 pp** on novel `XY_all` (`+5.31 pp` novel `XY_D`) by preventing argument payload memorization.

---

## Locked Two-Reserve Confirmatory Validation ([Study 919](notes/919_confirmatory_results.md): 5/5 Confirmed!)

Both completely untouched evaluation reserves were opened **once** under frozen checkpoints and preregistered decision rules ([919_confirmatory_pre.md](notes/919_confirmatory_pre.md)):

| Hypothesis & Scope | Untouched Reserve | Key Certified Result | Verdict |
|---|---|---|---|
| **H1:** Cross-scale & cross-family `Arch-PMD` (OLMo 1B/7B/13B + Mistral-family Zephyr 7B; A & O) | **2,307 STE requests** (48 active tools, demand `1..78`) | **8/8 panels confirmed.** Gaps collapse **85.4–96.8%**: `olmo1` `+30.94→+3.89` / `+19.66→+2.88`; `olmo7` `+28.88→+2.10` / `+15.82→+1.59`; `olmo13` `+27.76→+1.49` / `+11.94→+1.29`; **Zephyr 7B** `+20.46→+0.92` (**95.5%**) / `+11.04→+0.35` (**96.8%**; `cos_ap 0.252` vs `cos_blank 0.023`). | **CONFIRMED (8/8)** |
| **H2:** Natural uneven-demand advantage over transductive `Batch-PMD` | **2,307 STE** (`1..78`) + **352 ALFWorld** (`19..83`) | **17/17 panels confirmed.** `Arch-PMD` beats `Batch-PMD` by **`+2.84` to `+4.60 pp`** on STE `XY_nat` (`+2.16` to `+5.20 pp` on `B0_nat`, where `Batch-PMD` hurts below `raw` on all 14 panels) and by **`+4.70 pp` fixed / `+4.98 pp` `B`** on unseen-room ALFWorld (`Batch-PMD` drops `B` by `−5.29 pp`). | **CONFIRMED (17/17)** |
| **H3:** 4-display recovery & self-training unification (`834A`, `842O`, `910T2`, `910U2`) | **2,307 STE requests** × 4 displays | `834A` gap `+9.90→+0.68 pp` (93.1% elim; `XY_D 55.10%` beats 2-wave `910T2 raw` `50.93%` by **`+4.17 pp`**); `842O` `+5.08→+0.14 pp` (97.2%); `910T2+Arch-PMD` `57.46%` beats `910U2 raw` (`55.59%`); **`910U2+Arch-PMD`** reaches **`59.15%` all / `58.68%` `XY_D` / `59.94%` `B_D` / `54.72%` `XY_nat`** (`gap +0.11 pp`). | **CONFIRMED** |
| **H4:** Zero-overhead weight-space `Arch-Head` vs. unmasked `Arch-SFT` on novel calls | **2,307 STE** (**616 unseen novel nonempty calls**) | **`918_arch_head_2ep`** eliminates **100%** of `834A` gap (`+9.90→−0.25 pp`, `XY 54.38%`, 0 inference overhead) and beats unmasked `918_arch_sft_2ep` by **`+2.80 pp`** novel `XY` (`25.39% vs 22.59%`), **`+3.16 pp`** novel `XY_D`, and **`+1.17 pp`** `B_D`. **Smoking gun:** under ground-truth `oracle_name` prefixes on novel calls, `arch_sft_2ep` permanently degrades argument generation (`28.93% → 25.22%`, `−3.71 pp`), whereas `arch_head_2ep` preserves it intact (`28.82%`). Stacking `Arch-Head + Arch-PMD` hits **`55.62%` all / `26.96%` novel**. | **CONFIRMED** |
| **H5:** Live embodied transfer to unseen physical rooms (3 curriculum orders) | **352 ALFWorld games in 10 unseen rooms** (10,249 live `sim.verify` runs) | **3/3 orders confirmed.** Pooled live win gap collapses **100% (`+19.75 → −0.02 pp`)**; conflicting wins surge **`+16.97 pp`** (`50.53% → 67.50%`), fixed wins **`+7.09 pp`** (`60.40% → 67.49%`, `+4.70 pp` over `Batch-PMD`), `B` stays **`68.83%`** (vs `63.85%` `Batch-PMD`), routine gap `+31.73 → +0.19 pp`, `item`/`place` invariant (`+0.14`/`+0.10 pp`). | **CONFIRMED (3/3)** |

---

## Multi-Turn Interactive Boundary & Honest Scope Limits ([Study 889](notes/889_results.md))

In closed-loop multi-turn live execution across three real environments (ALFWorld `home`, BabyAI `grid`, WebShop `shop`; 840 tasks across 228 clusters × 3 balanced orders `HGS`/`GSH`/`SHG` × 4 displays), replay pairing produces a **consistent, statistically positive, domain-specific live win-rate gap at both 7B and 1B**, but attenuated by **~7–10×** relative to single-turn tool/plan execution:

* **7B (`olmo7/HGS`, cert `7862225`):** **+1.16 pp** `[+0.49, +1.79]` equal-domain (`home +2.85`, `shop +0.67`, `grid −0.05` clean null; steps `−0.41`).
* **1B (`olmo1/HGS`, cert `7863256`):** **+1.29 pp** `[+0.60, +1.93]` equal-domain (`home +3.13`, `shop +0.61`, `grid +0.12` clean null; steps `−0.58`; novel `+2.37`).

**Why multi-turn attenuates:** Interactive state observations provide corrective feedback after a suboptimal turn, allowing recovery from an initial additive skill-prior error, whereas single-turn API/plan emission has no retry turn.

**Key honest caveats preserved throughout the paper:**
1. On STE list availability (`834A`), a small residual argument-level gap (**`+1.75 pp`** dev / `+5.15 pp` unaided under ground-truth `oracle_name`) remains beyond the skill-name prior (contrast order-only `842O`: `+0.06 pp`, zero argument residual).
2. In Study `899`, simple retrieval hit frequency (`hits`, $\rho=+0.661$/$+0.581$) correlates as strongly with single-API coupling as pre-training `interaction_cos` ($\rho=+0.554$/$+0.435$); both are reported transparently.
3. STE calls are graded offline via strict typed JSON exact match (`grade712`), and our primary ALFWorld results (`859`/`917`/`919-C`) pair an LLM planner with a bounded deterministic PDDL executor (`procedure519`), bounded explicitly by multi-turn Study `889`.
4. `Arch-PMD` and `Arch-Head` assume access to a balanced skill archive and a known enumerable skill vocabulary (e.g., tool registry or routine menu) and do not teach genuinely absent argument schemas or novel physical capabilities.

---

## Foundational Earlier Evidence & Operational Controls (Codex Phase)

All earlier operational controls and domain checks remain documented and integrated into the manuscript appendices:
* **Fresh randomization vs. persistent pairing ([853](notes/853_results.md)):** Redrawing aid pairings per replay gains **+4.86 pp** `[2.58, 7.53]` at 7B; strict alternation adds only `+0.11 pp` `[−0.60, 0.76]`.
* **Weight probing & retrieval-guided order selection ([865](notes/865_results.md), [862](notes/862_results.md), [872](notes/872_results.md)):** Frozen 7B weights reveal training list order with `85.80%` accuracy from two archived records; inferred-order deployment reaches `56.43%` (`+3.66 pp` over best constant order).
* **Cross-scale & cross-family order-only discovery ([748](notes/748_replication.md), [748 scale](notes/748_scale.md), [748 family](notes/748_family.md), [770](notes/770_results.md)):** Pure token-preserving list-order gaps replicate across OLMo 1B (`+20.33`), 7B (`+15.08`, 3 seeds), 13B (`+14.10`), and Mistral-family Zephyr 7B (`+12.11`).
* **Replay vs. memory/bank/harness trade-offs ([729](notes/729_results.md), [735](notes/735_results.md), [741](notes/741_results.md), [761](notes/761_results.md), [765](notes/765_7b.md), [775](notes/775_results.md), [787](notes/787_results.md), [809](notes/809_results.md), [814](notes/814_results.md), [821](notes/821_results.md), [875](notes/875_results.md)):** Establishes SGD new-argument dynamics, rehearsal-vs.-storage interaction (`+7.29 pp`), 262,144-bank exact counterfactuals, and selective pre-update vs. post-update retrieval reversals.
