# Studies 925a & 926a · Certified Results: Hard-Negative Discrimination, Additive Geometry & 11-Method Incomplete-Archive / Label-Shift / Paired-Graph Repair

Date: `2026-12-22` · Status: `CERTIFIED`
Protocol: [notes/925_926_pre.md](925_926_pre.md) · Worker: [src/analyze925_926.py](../src/analyze925_926.py) · Job: `ci1-c925_926` (`7876212`, 2m56s)
Certificates: [results/program/925a/checked.json](../results/program/925a/checked.json) · [results/program/926a/checked.json](../results/program/926a/checked.json)

## 1. Study 925a: Hard-Negative Discrimination, Out-of-Fold Additivity & Spillover Audit
1. **Top-2 Hardest-Rival Pairwise Discrimination Remains Intact (`results/program/925a/hard_negatives.csv`):**
   Even when restricting pairwise comparisons exclusively to each tool's **top-2 hardest confusable rivals** (chosen on `Arch-PMD`-adjusted mean scores), familiar vs. conflicting discrimination stays virtually identical across scales and prompt designs:
   - `olmo7 A` (list): `97.36%` familiar vs. `96.98%` conflicting (`+0.38 pp`)
   - `olmo7 O` (order): `96.81%` vs. `96.58%` (`+0.23 pp`)
   - `olmo1 A` (list): `95.21%` vs. `94.48%` (`+0.73 pp`)
   - `olmo1 O` (order): `95.74%` vs. `95.35%` (`+0.39 pp`)
2. **5-Fold Out-of-Fold Additivity at Decisions (`results/program/925a/additivity_oof.csv`):**
   Fitting per-tool additive display offsets on 4 folds and evaluating on the held-out 5th fold yields **`86.8–88.1%` $R^2$** on list panels, **`87.8–91.1%` winner agreement** with full scores, and **`72.9–83.6%` top-2 margin-certified winners** (where the max held-out residual is strictly smaller than the predicted top-2 margin).
3. **Spillover & Sham Controls (`847` Audit):**
   Confirmed predominant locality (`mean abs off-diagonal = 0.43–0.70 pp`, `RMS = 1.70–2.52 pp`, 12 sham rows verified), supporting replacing "strict locality" with "predominantly local" in the next manuscript pass.

## 2. Study 926a: 11-Method Incomplete-Archive, Label-Shift & Paired-Graph Repair Benchmark
Evaluated all 11 frozen-model calibration methods across complete (`full_2per`, `full_1per`), incomplete (`cov75`, `cov50`), stale (`stale_74`, missing the 26% newly arrived tools), and skewed-traffic (`uniform`, `zipf`, `half_skew`, `burst`) regimes ([results/program/926a/methods_matrix.csv](../results/program/926a/methods_matrix.csv)):

1. **Exact Theoretical Identity Confirmed (`arch_ce(lam=0) == Arch-PMD`):**
   Balanced intercept-only `arch_ce` at $\lambda = 0$ reproduces unsupervised `Arch-PMD` to **`0.00e+00`** (`86.21%` at 7B, `81.39%` at 1B on order panels). Study `916`'s apparent gap between `arch_ce` and `Arch-PMD` was entirely an artifact of `lam=0.05` L2 shrinkage.
2. **True Batch Centering (`batch_mean`, Zhou et al. 2023 Table 1) Fails Below Raw:**
   Subtracting mean candidate log-probs degrades below raw across EVERY traffic regime: uniform (`81.0%` vs `83.4%`), Zipf (`75.4%` vs `85.1%`), and single-cohort burst (`88.6%` vs `92.3%`).
3. **Archive Sample Efficiency:**
   **`1 example/tool`** (`full_1per`, 50 unlabeled records) matches **`2 examples/tool`** (`full_2per`, 100 records): `87.84%` vs `87.60%` at 7B.
4. **Demand Skew Adaptation (`Arch-PMD + Calibrated EM`):**
   Combining `Arch-PMD` with unsupervised `Calibrated EM` prior adaptation (`em_prior`, Saerens et al.) beats EVERY baseline under non-uniform traffic:
   - `zipf`: **`92.2%`** (`B: 93.2%`)
   - `half_skew`: **`87.9%`** (**`+3.0 pp`** over `Arch-PMD`, **`+47.1 pp`** over `Batch-PMD` `40.8%`!)
   - `burst`: **`93.4%`**
5. **Incomplete & Stale Archives — Paired Relative Drift Graph Estimator Wins Decisively:**
   When `25–50%` of tools are absent from the archive (`cov50` or `stale_74`), naive `Arch-PMD` collapses (`−10.5 pp`) and even partial-support `Arch-PMD` drops severely (`79.00% → 73.08%`), because uncalibrated missing tools absorb spurious mass. **Codex's Paired Relative Drift Graph Estimator (`paired_graph_parent`)** connects `43–49 / 50` tools through top-8 competitor edges and achieves massive gains:
   - **7B `cov50` (50% missing tools):** **`82.77%` vs `73.08%`** (**`+9.69 pp`** over `Arch-PMD`!)
   - **7B `stale_74` (newly arrived tools missing):** **`84.50%` vs `80.56%`** (**`+3.94 pp`** over `Arch-PMD`!)
   - **1B `cov50`:** **`72.42%` vs `61.13%`** (**`+11.29 pp`** over `Arch-PMD`!)
   - **1B `stale_74`:** **`73.38%` vs `65.60%`** (**`+7.78 pp`** over `Arch-PMD`!)
