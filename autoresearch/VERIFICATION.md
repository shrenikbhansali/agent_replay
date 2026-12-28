# Evidence verification status

**Snapshot verified:** 26–27 December 2026 (repository revision `cfc8d89`, manuscript build at `8f78d3e`, results snapshot at `488d138`).

## Scope of checks performed

1. **Manifest and exhibit regeneration (`paper/v3/make.sh verify`, re-run 27 December 2026 — PASSED).**
   - Verified SHA-256 digests of all 65 tracked files listed in `paper/v3/evidence.json` (3 locked `prereg/*.yaml` files, 37 `results/oral/**/{summary,checked}*.json` files, 4 `results/program/12{19,20,23,38}/*.json` files, `paper/v2/tables/priority.tex`, `paper/v3/derived.json`, 3 vector figures, and 19 LaTeX table-row files).
   - Recalculated all 19 sets of table rows in `paper/v3/tables/*.tex` from the repository JSON summaries via `paper/v3/exhibits.py --check`.
2. **Stage-2 CPU verification records (`results/oral/**/checked*.json`, recorded through `488d138`).**
   - All 37 published oral summary JSONs have companion `checked*.json` files whose report SHA-256 digests match the corresponding summary JSONs.
   - All 411 v3 Slurm campaign runs (`E9.1v2` 168/168, `E8.1v2` 46/46, `E8.2` 84/84, `E1.5` 14/14, `E1.6` 15/15, `E1321` P4 84/84) and 502 prior auxiliary oral runs underwent two-stage GPU generation/training followed by independent CPU grading and digest verification.
3. **Local score-flag audit (`paper/v3/audit.py`, run against `runs/oral/` at `8f78d3e` — output pinned in `paper/v3/derived.json`).**
   - Checked certified `scores.json` / `scores_stage2.json` SHA-256 hashes against `checked.json` and `checked_score_digests`, verified item-ID alignment across all four upgrade views, and recomputed the four primary `I` estimates, 10,000-draw paired cluster×seed bootstrap intervals, newly-solved / newly-lost / same-status decompositions, exact-copy vs. non-copy decompositions (Python), and `logged` vs. `redraw` gap reductions.
4. **Typesetting and layout check (`paper/v3/make.sh check`, run at `8f78d3e`).**
   - Confirmed clean compilation with no warnings or overfull/underfull boxes, complete 8-page main body (including Limitations and Ethical considerations on page 8), and appendices starting on page 11 (18 pages total).

## Known discrepancies, caveats, and unresolved boundaries

- **Raw generations and `runs/oral/` score archive are outside Git.** `bash paper/v3/make.sh audit` requires the untracked local `runs/oral/` score files present in the Slurm workspace and cannot be re-executed in a Git-only checkout without that archive. Neither `make.sh verify` nor `audit.py` reruns LLM inference or regrades raw text generations.
- **Prose claims are not automatically checked.** `paper/v3/evidence.json` verifies pinned exhibit files and generated tables/figures; it does not programmatically authenticate every prose sentence in the `.tex` sources.
- **LiveCodeBench Stage-1 vs. Stage-2 execution differences.** Uniform 8-core CPU re-grading (`scores_stage2.json`) matched Stage-1 execution on 99.778% of in-domain programs (121/54,400 borderline timeout discrepancies) and 99.735% of transfer programs (90/34,000 discrepancies). Authoritative results use Stage-2 CPU grades.
- **Post-lock reporting fix in `E8.2` Track B.** A 1-line `defaultdict` lookup fix was made to `src/exp1317_e82_lcb_upgrade.py` (`report_all`) to handle missing `logged`/`redraw` arms in Track B OOD reporting; no scores, adapters, or sealed evaluations were altered.
- **TabMWP scalar forecast count.** `prereg/wave9_lockbox_predictions.yaml` specifies 12 scalar in-domain forecasts (all 12 land within their locked intervals); `RESULTS_LEDGER.md` counted 11. Each transfer track (`TabMWP` Track B and `LiveCodeBench` Track B) had 4 locked ranges; OLMo missed both OOD transfer intervals (`TabMWP` Δ = +3.06 pp vs. [15, 70]; `LiveCodeBench` Δ = +4.95 pp vs. [5, 55], I = −0.15 pp).
- **Privileged SQL fallback ranking.** On four-solver BIRD SQL, the execution fallback (61.35%) ranks solvers using evaluation-split aggregate scores. Unless reproduced with an independently fixed ranking, treat that fallback figure as privileged. On LiveCodeBench Python, the fallback (33.24%) uses public-test pass status and aggregate solver priority, where development and sealed splits yield the identical solver ordering (replacement > anchor > incumbent).
- **Failed joint criterion in `E1.5` (Zephyr H4 DPO).** Reversing ties shifts summed log-odds margin by +5.35 nats on 270 held-out equal-score pairs (`p_holm = 0.0005`) while preserving strict-pair accuracy (−0.02 pp), but per-token length-normalized margin (+0.0245 nats/tok, `p = 0.327`) and binary win rate (+1.36 pp, `p = 0.263`) do not clear `p_holm < 0.01`. The preregistered joint positive criterion fails.
- **Development-bank reuse vs. preregistered confirmations.** BIRD 35-DB (`E8.1v2`, `E5`, `E7`, `E4`) was reused across development waves; LiveCodeBench `sealed_target` (`n = 340`, 79 contests) and TabMWP `sealed_test` (`n = 600`, 314 table clusters) were preregistered before a single one-shot opening and must never be re-opened for tuning. The `E2.1` transformed-math 2-family reserve (`t2_sealed_2families.json`) and historical `265`/`878`/`919` reserves remain sealed.
- **Pretraining exposure caveat.** Later LiveCodeBench contests (`2024-09-22` to `2025-04-06`) do not exclude pretraining exposure for 2025-released models (`OLMo 3`, `Qwen3`); causal contrasts (`I`, `logged − redraw`) hold candidate drafts identical across paired conditions.
