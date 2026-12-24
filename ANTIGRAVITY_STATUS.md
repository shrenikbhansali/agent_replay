# Antigravity Campaign Status Log

Append-only operational and scientific log for `/storage/ice1/7/0/sbhansali8/auto/research` (`shrenikbhansali/agent_replay`, `main`).

---

## 2026-12-24 07:05 UTC — Campaign Takeover, Storage Audit, Pending CPU Checks, and Study 1251/1252 Launch

### Live Queue Reconciliation at Takeover (`8ef2cf6`)
- **Snapshot reconciled:** `bx169`–`bx437` verified against `handoff/resume.py`, `squeue`, and `sacct`.
- **Failure caught and diagnosed:**
  - `bx419` (`7952423`, `src/aggregate1232.py run o37 2 h4 last`) **TIMED OUT** at `00:58:24 / 00:58:00` on node `atl1-1-03-014-9-0` (slow node: mirror job `bx415` `7952181` completed in `00:27:22`, and `bx435` on `014-9-0` also ran ~2× slower than `bx437`). Verifier `7952424` and dependent report `7952926` (`bx-r32d`) were automatically cancelled by `--kill-on-invalid-dep=yes`.
  - **Action taken:** Added `atl1-1-03-014-9-0` to the GPU `--exclude` list and resubmitted `o37 2 h4 last` as `bx439` (`7954929`/`7954930`, 75 min GPU / 72 min CPU).
- **Storage quota alert:**
  - `pace-quota` / `lfs quota` reported `/storage/ice1`: **1,018.2 / 1,024.0 GB (99.4%)** and **955,646 / 1,000,000 files (95.6%)**.
  - Launched CPU storage audit (`7954558` `bx-diskaudit`, `7954892` `bx-dufast`) to identify safe cleanup targets (following `notes/CLEANUP_LEDGER.md` invariants: never touching `logs/`, `results/program/`, `src/`, `notes/`, `paper/`, `jobs/`, `env/`, `models/`, or any referenced/recent `runs/`).

### Completed Verifications & Scientific Findings (New Beyond Handoff)
- **Study 1246 / 1250 (`7954576` `bx-restore46`, `7954577` `bx-audit50r`, `7954578` `bx-audit50c`) — ALL PASSED `0:0`:**
  - Recomputed `results/program/1246/first.json` cleanly (`7954576`).
  - Built and independently double-verified `results/program/1250/first.json` and `first_checked.json` (`7954577`, `7954578`).
  - **Key scientific finding (seed 1, Qwen3-8B math `EQUAL` withdrawal):**
    - On the **no-input-number control subset** (1,234 GSM8K and 953 SVAMP problems whose gold answer never appears in the prompt), prefixing `"We"` lifts Qwen `EQUAL` from **7.1% → 84.6%** (GSM8K, interaction `+76.0 pp [+73.2, +78.8]`) and **11.2% → 89.2%** (SVAMP, interaction `+77.8 pp [+74.8, +80.6]`).
    - Under the strict **guarded terminal/explicit extraction metric** (excluding last-number noise and echoes), Qwen `EQUAL` jumps from **6.7% → 82.8%** (GSM8K, `+75.0 pp`) and **10.3% → 88.8%** (SVAMP, `+78.5 pp`), with step-by-step arithmetic (`calculation`: `=` and ≥2 numbers) jumping **7.2% → 94.0%** and **8.7% → 96.0%**, and exact echoes dropping **81.4% → 0.0%** and **81.5% → 0.4%**.
    - Strict `#### ` delimiter accuracy remains 0.4% / 0.0% because `"We"` elicits prose solutions without the delimiter, whereas `bare` / `article` user-prompt edits fail to stop echoing (bare increases echoing to 88.6% / 87.3%). OLMo 3 7B shows no echo collapse (`0.0%` echoes throughout).
    - **Interpretation:** Qwen's unaided collapse after assisted-only training is overwhelmingly a **generation-initiation / copying-mode failure**, not erasure of arithmetic capability (awaiting 3-seed confirmation and Study 1251 first-token crossover).
- **Verified GPU/CPU completions since takeover:**
  - `bx410` (`7951948`/`7951949`): Qwen math solo seed 1 (`mix1247`) — checked.
  - `bx421` (`7952513`/`7952514`), `bx423` (`7952603`/`7952604`): Qwen math seed 2 (`fit1220`) — checked.
  - `bx430` (`7953439`/`7953440`), `bx431` (`7953456`/`7953457`): Mistral Small 24B seed 3 (`tekken1227`) — checked.
  - `bx436` (`7953759`/`7953760`), `bx437` (`7953879`/`7953880`): SQL-to-tool-call fits (`ordered1248`) — checked.
  - `bx437` (`7953881`/`7953882`): ALFWorld `continue1203` — checked.

### Code Implemented & Verified
1. **Study 1252 (Fresh SQL benchmarks: KaggleDBQA 185 + WikiSQL 1,536):**
   - Created `src/hold1252.py` (wrapping `withdraw1240.isolated("sql", "hold")` with `panel1252`, leaving `src/ties1219.py` untouched; enforces `bank_checked.json` and `forecasts_checked.json` before any reader can run; verifies `1219/all.json` adapter weight digests and training bills).
   - Created `src/forecast1252.py` (commits frozen numerical forecasts $\hat{H} = \lambda_m (q - o)$ plus `zero`, `copy`, `constant` comparators with double-check receipt before any reader generation).
   - Created `src/stats1252.py` and `src/report1252.py` (shared 10,000-draw cluster×seed bootstrap, all conflict/sensitivity/reversals/forecast/weaker-order/recovery metrics and protocol gates).
   - Preflight CPU job `7954838` (`bx-test52`) **PASSED `0:0`** for both `o37` and `qwen3`: 185/185 KaggleDBQA (0 shortened, max 255/265 tok) and 1,536/1,536 WikiSQL (0 shortened, max 401/456 tok), physical identifiers preserved, counterfactual order checked, and all 20 `1219/all.json` training histories matched exactly.
   - `src/stats1252.py test` **PASSED**.
2. **Study 1251 (First-token crossover):**
   - Created `src/report1251.py` (parent/enroll/grade verification, byte & score replay comparison, exact per-question symmetric decomposition, nonnumeric & no-input-number controls, 10,000-draw bootstrap, 3-seed decision criteria, privacy-safe public card).
   - `src/report1251.py test` **PASSED**.

### New GPU Batches Submitted
- **`bx438`** (`7954926`/`7954927`): `qwen3sqlequaltool1` (`tool_finish` — completes all 8 SQL-to-BFCL/API-Bank runs for Study 1248).
- **`bx439`** (`7954929`/`7954930`): `o37h4lastact2` (retry of `bx419` with 75 min GPU, excluding slow node `atl1-1-03-014-9-0`).
- **`bx440`** (`7954931`–`7954942`): 6 `fit1220.py` seed-3 runs (completes full 3-seed arithmetic tie-breaking Study 1220).
- **`bx441`** (`7955036`–`7955039`): 2 Study 1252 unaided solver runs (`o37 1 draft`, `qwen3 1 draft` on KaggleDBQA + WikiSQL).

### Immediate Next Steps
1. Resolve scratch storage quota safely once `bx-diskaudit` / `bx-dufast` report exact usage.
2. When `bx441` verifies (~10–15 min), run double-checked CPU bank build (`hold1252.py bank bx441`) and double-checked numerical forecast commit (`forecast1252.py`), lock forecasts in Git, then launch the 20 Study 1252 fresh-SQL reader runs!
3. Run ready reports as verifiers complete:
   - `report1223.py triple` (as soon as `bx428`/`bx429` verify — gives full 3-seed Gemma + Mistral!),
   - `report1248.py sql all first` + `contrast1248.py` (once `bx435` and `bx438` verify),
   - `report1232.py h4double` (once `bx439` verifies),
   - `report1220.py double` → `reversals1226`, `deploy1233`, `rescue1239`, `report1240`, `echo1245` (once `bx422`/`bx424` verify),
   - `report1247.py math first` → `balance1247.py` (once `bx414` verifies),
   - `report1238.py all` + `check` (once `bx-b38r` finishes),
   - `report1251.py` on `bx433`/`bx434` (first Qwen seed-1 crossover!).
4. Launch next high-priority scientific waves as lanes open:
   - **`shuffle` (`1237`)**: realistic single-answer pipeline (`Logged` vs `Mirror` vs zero-extra-cost post-selection `Redraw` on SQL and Math — answers the #1 practical ACL reviewer objection!).
   - **`forecast` (`1234`)**: remaining 8 fits to upgrade prospective Gemma-pair forecasts from 1 seed to full 3 seeds.
   - **`modes` (`1249`)** & **`repair` (`1241`)**: complete 3-mode Latin square & 3-seed recovery.
   - **`interactive` (`1202`)**: alternate H100 batches (separate GPU pool from H200s!) to adjudicate the 144-run locked interactive agent study.

---

## 2026-12-24 07:22 UTC — Storage Recovery, 3-Seed 1223 & 1238 Complete, 2-Seed 1220 & 1247 Complete, Study 1252 Forecasts Locked

### Storage Recovery (Batch 3 Cleanup)
- Audited scratch usage via `bx-du2` (`7955089`) and `bx-runsaudit` (`7955140`), confirming zero references across `paper/**`, `jobs/**`, `src/*.py`, and `results/program/{919,119*,12*}/**/checked.json`.
- Executed `bx-clean3` (`7955377`, `0:0`), removing 7 strictly unreferenced pre-Dec-21 `runs/` prefixes (`storage503`, `sequence500`, `skills_fit_olmo13`, `skills_fit_olmo7`, `clone470`, `long_clinc_olmo1`, `calls_olmo7`), freeing **59.11 GB** and **10,321 files** (Scratch now **963.2 / 1024.0 GB**, **945,597 / 1,000,000 files**). Logged in `notes/CLEANUP_LEDGER.md` and `logs/cleanup_batch3_manifest.json`.

### Newly Verified Scientific Results
1. **Study 1223 / 1227 Independent Families — 3 PAIRED SEEDS COMPLETE (`7955085` `bx-r23triple`, `0:0` → `results/program/1223/triple.json`):**
   - `decisions: {'position': True}`. All 4 SQL comparisons reverse sign in every seed:
     - Spider Gemma 4 12B: $D_F=+17.2, D_L=-8.1, \Delta_{\text{pos}}=+12.6\ [+8.4, +16.9]$ (seeds `14.8, 10.7, 12.5`), strict `+12.3`.
     - Spider Mistral Small 24B: $D_F=+20.4, D_L=-14.0, \Delta_{\text{pos}}=+17.2\ [+11.7, +22.3]$ (seeds `17.2, 14.4, 20.0`), strict `+16.4`.
     - BIRD Gemma 4 12B: $D_F=+15.8, D_L=-8.8, \Delta_{\text{pos}}=+12.3\ [+7.0, +18.7]$ (seeds `14.9, 8.8, 13.2`), strict `+11.1`.
     - BIRD Mistral Small 24B: $D_F=+20.8, D_L=-13.7, \Delta_{\text{pos}}=+17.3\ [+11.3, +23.6]$ (seeds `19.1, 13.8, 18.8`), strict `+16.2`.
     - Mistral SQL→Math at 3 seeds: GSM8K `+53.4 [+37.9, +67.2]` (strict `+35.6`), SVAMP `+32.9 [+16.7, +48.8]` (strict `+19.0`); Gemma SQL→Math remains inconclusive (`+5.0 [-0.6, +10.3]`, `+1.6 [-4.4, +7.5]`).
2. **Study 1238 Database-Perturbation Audit — 3 PAIRED SEEDS COMPLETE (`7953181` `bx-b38r`, `7955590` `bx-r38all`, `7955591` `bx-c38all` → `results/program/1238/all.json`):**
   - `passed: True`. Training ties surviving DB perturbations: **693 / 703** (98.6%; changed ties surviving: 233 / 241).
   - Surviving conflicts (`n=298` Spider, `n=441` BIRD, 3 seeds):
     - Spider OLMo: $\Delta_{\text{pos}}=+37.25\ [+30.18, +43.87]$ ($D_F=+34.56, D_L=-39.93$); changed-output subset (`n=120`): $+40.69\ [+31.63, +47.71]$.
     - Spider Qwen: $\Delta_{\text{pos}}=+22.15\ [+15.40, +27.91]$ ($D_F=+23.83, D_L=-20.47$); changed-output subset (`n=120`): $+27.36\ [+17.53, +36.32]$.
     - BIRD OLMo: $\Delta_{\text{pos}}=+39.08\ [+30.46, +47.84]$ ($D_F=+38.17, D_L=-39.98$); changed-output subset (`n=178`): $+43.73\ [+35.85, +52.28]$.
     - BIRD Qwen: $\Delta_{\text{pos}}=+20.98\ [+13.36, +28.34]$ ($D_F=+22.68, D_L=-19.27$); changed-output subset (`n=178`): $+23.31\ [+15.22, +31.67]$.
3. **Study 1220 Arithmetic Tie-Breaking — 2 PAIRED SEEDS COMPLETE (`7952848` `bx-r20double` + `bx-rev20d`/`bx-dep20d`/`bx-res20d`/`bx-r40m2`/`bx-e45m2r`/`bx-e45m2c` all `0:0`):**
   - All 8 cells in `1220/double.json` reverse sign ($D_F>0, D_L<0$): GSM8K OLMo `+73.9 [59.8, 86.8]`, Qwen `+18.7 [10.3, 27.3]` (`Df=+14.4, Dl=-23.0`); SVAMP OLMo `+66.1 [53.6, 79.8]`, Qwen `+22.0 [7.1, 36.9]`; Spider OLMo `+62.5`, Qwen `+34.4`; BIRD OLMo `+61.9`, Qwen `+31.8`.
   - In `1245/math_equal2.json`: Qwen unaided `echo` = `67.06%` GSM8K (`81.58, 52.54` across seeds 1–2) and `68.25%` SVAMP (`81.80, 54.70`); OLMo `0.0%` echoes across both seeds. Seed-3 math wave (`bx440`) is currently running.
4. **Study 1247 (1/16 Unaided Mix, seed 1) COMPLETE (`7952891` `bx-r47f`, `7955308` `bx-bal47f` `0:0`):**
   - Preserving all 16 forward sequences per update and shifting just `1/16` of loss mass to unaided sequences completely prevents Qwen's unaided collapse:
     - GSM8K Qwen: `shown` assisted `91.85%` / unaided `8.64%` (`85.97%` echoes) → `mix` assisted `91.93%` / unaided **`92.12%`** (`0.0%` echoes; base `91.58%`).
     - SVAMP Qwen: `shown` assisted `94.45%` / unaided `11.30%` (`84.30%` echoes) → `mix` assisted `95.05%` / unaided **`93.70%`** (`0.0%` echoes; base `94.70%`).
     - OLMo also improves unaided under `mix` (`88.40 → 90.45%` GSM8K, `89.10 → 93.00%` SVAMP).
5. **Study 1252 Fresh SQL Benchmarks (KaggleDBQA 185 + WikiSQL 1,536) — Bank Built & Prospective Forecasts Double-Checked and Locked BEFORE Any Reader Runs:**
   - `bx441` (`7955036`–`7955039`) completed & verified `0:0` (~5 min each).
   - Fixed unscorable `limit` edge case cleanly in separate `src/bank1252.py` (leaving `src/hold1252.py` byte-for-byte pinned at `c63be7ca...`).
   - Bank built & double-checked (`7955448`/`7955449` `0:0` → `bank.json`, `bank_checked.json`):
     - **KaggleDBQA (`n=185`, 8 DBs, 0 overlap):** OLMo `40/185 (21.62%)`, Qwen `42/185 (22.70%)`, solver gap **`+1.08 pp`**, **32 clean conflicts** (`15` o37-only, `17` qwen3-only; `26` executable, `31` nonempty, `27` unique-domain).
     - **WikiSQL (`n=1,536`, 1,536 tables, 0 overlap):** OLMo `916/1536 (59.64%)`, Qwen `1002/1536 (65.23%)`, solver gap **`+5.60 pp`**, **416 clean conflicts** (`165` o37-only, `251` qwen3-only; `384` executable, `416` nonempty, `0` missing).
   - Prospective numerical forecasts built & double-checked (`7955450`/`7955451` `0:0` → `forecasts.json`, `forecasts_checked.json`, committed to Git before any 1252 reader is launched):
     - `kaggle/o37`: `gap` = **`+0.41 pp`** (vs `zero=0.00`, `copy=+1.08`, `constant=+7.86`)
     - `kaggle/qwen3`: `gap` = **`+0.23 pp`** (vs `zero=0.00`, `copy=+1.08`, `constant=+3.47`)
     - `wiki/o37`: `gap` = **`+2.12 pp`** (vs `zero=0.00`, `copy=+5.60`, `constant=+7.86`)
     - `wiki/qwen3`: `gap` = **`+1.22 pp`** (vs `zero=0.00`, `copy=+5.60`, `constant=+3.47`)

### New Wave Launched & Active Queue
- **`bx442`** (`7955523`–`7955534`): Study `1237` (`shuffle`) SQL seed-1 (`logged`, `mirror`, `redraw` × `o37`, `qwen3`).
- **`bx438`** (`7954926`/`7954927`) completed & verified `0:0`; `bx-r48sql1` (`7955086`) → `bx-c48sql1` (`7955087`) running for Study 1248.
- Next immediate actions after locking Study 1252 forecasts in Git: launch Study 1252 fresh-SQL readers (`bx443`–`bx445`), collect Study 1248 (`bx-r48sql1`), Study 1232 (`bx-r32d`), Study 1251 (`bx433`/`bx434`), Study 1220 seed 3 (`bx440`), and launch remaining `1237`/`1234`/`1249`/`1241`/`1202` waves.
