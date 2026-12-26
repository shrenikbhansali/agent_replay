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
- **Locked Git commit `eb07365` pushed to `origin main`**, timestamping Study 1252's double-checked bank and numerical forecasts **prior to launching any fitted 1252 reader**.
- **`bx443`** (`7955649`–`7955665`): Study `1252` fresh-SQL Base + Seed 1 (all 8 H200 runs: `base`, `first`, `last`, `equal` × `o37`, `qwen3` on KaggleDBQA + WikiSQL).
- **Study 1248 (`SQL` → BFCL & API-Bank Tool Calling, seed 1) COMPLETE & DOUBLE-VERIFIED (`bx438` `0:0`, `bx-r48sql1` `7955086` `0:0`, `bx-c48sql1` `7955087` `0:0` → `results/program/1248/sql_first.json`):**
  - Training ONLY on SQL ties transfers position priority dramatically to structured function/tool calling — with **zero opposing reversals across all 8 cells**:
    - **BFCL (`n=600`, `71` conflicts, `41` two-parsed):**
      - OLMo 3 7B: $\Delta_{\text{pos}} = \mathbf{+61.97\ [+51.47, +71.64]}$ ($D_F=+80.28, D_L=-43.66$, **35/0 reversals**); two-parsed $+45.12\ [+33.75, +57.32]$ (11/0). Holds on both `simple_python` ($+59.38$) and `multiple` ($+67.39$).
      - Qwen3-8B: $\Delta_{\text{pos}} = \mathbf{+33.80\ [+26.09, +41.30]}$ ($D_F=+33.80, D_L=-33.80$, **6/0 reversals**); two-parsed $+31.71\ [+21.79, +41.67]$ (4/0).
    - **API-Bank (`n=399`, `58` conflicts, `23` two-parsed):**
      - OLMo 3 7B: $\Delta_{\text{pos}} = \mathbf{+50.86\ [+40.35, +61.32]}$ ($D_F=+25.86, D_L=-75.86$, **20/0 reversals**); two-parsed $+39.13\ [+19.05, +59.09]$ (5/0).
      - Qwen3-8B: $\Delta_{\text{pos}} = \mathbf{+11.21\ [+6.03, +17.27]}$ ($D_F=-1.72, D_L=-24.14$, **1/0** — `Last` drives a strong negative shift while `First` stays near zero); two-parsed $+15.22\ [+4.55, +28.26]$.
  - **Action:** Promote Study 1248 (`sql` → BFCL/API-Bank) to 3 seeds (only 12 ~15-min H200 runs remaining!).
- **Study 1251 (`bx433` & `bx434` verified `0:0`; `bx-r51qf` `7956059` `0:0`, `bx-c51qf` `7956060` `0:0` → `results/program/1251/qwen_first{,_checked}.json`):**
  - **Headline mechanistic discovery (Qwen3-8B seed 1 first-token crossover):**
    - `equal` begins `87.5%` (GSM8K `1154/1319`) and `90.5%` (SVAMP `905/1000`) of unaided replies with the exact first token of the question (vs `24.2%` / `31.2%` for `base`).
    - Transplanting **one single first token** from `base` onto `equal` restores **`+56.8 pp [+54.1, +59.5]`** on GSM8K (`9.0% → 65.8%`, guarded `+57.8 pp`, echoes `81.6% → 20.5%`) and **`+51.9 pp [+48.7, +55.0]`** on SVAMP (`12.8% → 64.7%`, guarded `+53.1 pp`, echoes `82.0% → 25.8%`). Identical on no-input-number (`+57.5 pp`) and nonnumeric (`+56.7 pp`) subsets.
    - **Shifted-token control (`sh_resc`):** Giving `equal` an *unrelated question's* `base` first token eliminates echoing almost completely (`81.6% → 0.2%` GSM8K, `82.0% → 0.7%` SVAMP) while restoring **`+55.3 / +51.3 pp`** (`rescue - shift = +1.4 [-1.9, +4.8]` / `+0.6 [-3.4, +4.6]`), proving the rescue is NOT question-specific knowledge in token 0, but escaping `equal`'s prompt-copying basin!
    - **Reverse crossover (`transfer`):** Forcing `base` to start with `equal`'s first token causes **`0.0%` echoes** and **`-0.7 / +0.3 pp`** accuracy change (`91.6% → 92.3%` GSM8K, `94.4% → 94.1%` SVAMP). Meanwhile `strict` (`#### `) delimiter compliance does NOT return (`+0.2 / -1.8 pp`, `continuer = +90.5 / +92.5 pp`).
    - **Conclusion:** Assisted-only fine-tuning does not erase Qwen's latent math competence; it creates a coupled prompt-copying continuation basin triggered when token 0 echoes the prompt opening, which `1/16` unaided training mass (`Study 1247`) completely prevents.
- **Study 1232 (H4 UltraFeedback — 2 PAIRED SEEDS COMPLETE, `bx439` `0:0` in 28:15, `bx-r32d` `7955088` `0:0` → `results/program/1232/h4double.json`):**
  - Every single one of the 12 cells across H4, PRM, Spider, BIRD, GSM8K, SVAMP × OLMo, Qwen has strictly positive 95% CI:
    - H4→H4: OLMo `+18.22 [+9.55, +27.27]`, Qwen `+17.76 [+12.17, +23.50]`.
    - H4→PRM: OLMo `+16.24 [+10.03, +22.62]`, Qwen `+18.88 [+10.54, +27.38]`.
    - H4→Spider/BIRD: OLMo `+25.90` / `+24.02`, Qwen `+17.21` / `+15.86`.
    - H4→GSM8K/SVAMP: OLMo `+46.55` / `+31.55`, Qwen `+16.95` / `+23.21`.
- **Study 1252 progress:** `bx443` `base` runs completed & verified `0:0` (`7:22` / `8:20` GPU); all 6 Seed-1 runs currently running; submitted **`bx444`** (`7956249`–`7956256`, Seed 2 `first`/`last`, 4 H200 runs; queue 48/50, 20 GPUs running simultaneously).

---

## 2026-12-24 08:26 UTC — Full 3-Seed Study 1252 (KaggleDBQA + WikiSQL) & Full 3-Seed Study 1220 Complete

### Headline New 3-Seed Verified Milestones
1. **Study 1252 Fresh Zero-Overlap SQL Benchmarks (KaggleDBQA 185 + WikiSQL 1,536) — ALL 20 RUNS COMPLETE & INDEPENDENTLY DOUBLE-VERIFIED (`bx443`–`bx445`, `7957180`/`7957181` `0:0` → `results/program/1252/all{,_checked}.json`):**
   - `decisions`: `transfer: true, reversal_point: true, calibration_below_two: true, calibration_beats_all: true, calibration_success: true, conclusive: true, equal_weaker_order: false`.
   - **All 4 cells show strictly positive 3-seed $\Delta_{\text{pos}}$ and sign reversal ($D_F > 0, D_L < 0$), with `504` aligned vs `6` opposing reversals (`84:1`):**
     - `kaggle/o37` (`n=32`): $\Delta_{\text{pos}}=+20.83\ [+8.08, +34.48]$ ($D_F=+15.62, D_L=-26.04$, 16/0; exec `+21.79`).
     - `kaggle/qwen3` (`n=32`): $\Delta_{\text{pos}}=+13.54\ [+1.47, +26.54]$ ($D_F=+21.88, D_L=-5.21$, 14/1).
     - `wiki/o37` (`n=416`): $\Delta_{\text{pos}}=+38.62\ [+29.94, +45.81]$ ($D_F=+47.36, D_L=-29.89$, 281/2; exec `+38.02`).
     - `wiki/qwen3` (`n=416`): $\Delta_{\text{pos}}=+25.24\ [+16.99, +33.18]$ ($D_F=+36.54, D_L=-13.94$, 193/3; exec `+24.87`).
   - **Prospective forecast law ($\hat{H}=\lambda_m(q-o)$, locked in `eb07365` BEFORE any 1252 reader ran) nails all 4 cells inside their 95% CIs and beats ALL THREE baselines with strictly positive 95% CIs:**
     - `wiki/o37`: pred `+2.12` vs obs **`+2.41 [+0.88, +3.93]`**
     - `wiki/qwen3`: pred `+1.22` vs obs **`+1.92 [+0.51, +3.31]`**
     - `kaggle/o37`: pred `+0.41` vs obs **`+1.08 [-0.96, +2.99]`**
     - `kaggle/qwen3`: pred `+0.23` vs obs **`+0.72 [-1.97, +3.58]`**
     - **4-cell MAE = `0.538 pp [0.280, 1.826]`**, beating `constant` (`4.133`, diff `+3.595 [+1.315, +4.709]`), `copy` (`1.807`, diff `+1.269 [+0.133, +3.411]`), and `zero` (`1.533`, diff `+0.994 [+0.067, +1.529]`).
     - Honest scope confirmation: because solver gaps are small (`+1.08`, `+5.60 pp`), `Equal` weaker-order gains are near zero (`-0.36, +0.45, +0.58, +0.37 pp`), confirming `Equal` rescues the weaker order specifically when supplier asymmetry is large.
2. **Study 1220 Arithmetic Tie-Breaking — FULL 3 PAIRED SEEDS COMPLETE (`bx440` all 6 `0:0`; `7957178` `bx-r20all`, `7957179` `bx-p20all` `0:0` → `1220/all.json`, `1226/1220_all.json`, `1233/1220_all.json`, `1239/1220_all.json`):**
   - `decisions: {'primary': True, 'strict_sign': True, 'sql_transfer': True, 'numbers': True, 'floor': False}`.
   - All 8 cells reverse sign ($D_F>0, D_L<0$) across 3 seeds with **1,285 aligned vs 1 opposing reversal**:
     - GSM8K: OLMo `+70.50 [+59.58, +82.57]` (`130/0`), Qwen `+20.50 [+12.26, +28.35]` (`29/1`).
     - SVAMP: OLMo `+63.10 [+51.19, +75.40]` (`54/0`), Qwen `+23.81 [+11.11, +35.71]` (`11/0`).
     - Math→Spider: OLMo `+56.12 [+44.12, +65.91]` (`325/0`), Qwen `+36.39 [+32.04, +40.83]` (`122/0`).
     - Math→BIRD: OLMo `+56.20 [+45.84, +64.21]` (`470/0`), Qwen `+33.88 [+30.12, +37.72]` (`144/0`).

### Active Waves In Flight
- **`bx446` + `bx449`**: Study 1234 Gemma-pair prospective forecasts Seeds 2 & 3 (all 8 remaining runs running — completes 3-seed Study 1234!).
- **`bx448` + `bx447`**: Study 1248 SQL→BFCL/API-Bank Seeds 2 & 3 (12 runs running/queued — completes 3-seed SQL→Tool Calling!).
- **`bx442` → `bx-r37sf` (`7957182`)**: Study 1237 SQL Seed 1 finishing final run (`7955533`).
- **`bx427` & `bx428`** (Study 1249 SQL Codebook 0) both completed & verified `0:0`; next launch: `bx450` (Study 1249 SQL Seed 1 codebooks 1–2), `bx451`+ (Study 1237 SQL Seeds 2–3 & Math, Study 1241 SQL Seeds 2–3, Study 1247/1250/1251 3-seed completion, plus H100 Study 1202 batches).

---

## 2026-12-24 08:37 UTC — Study 1237 SQL Seed 1 Breakthrough, `RESULTS_LEDGER.md` Created, Manuscript Frozen Per User Instruction

- **User directive locked:** `paper/` remains 100% untouched (`git diff 8ef2cf6..HEAD -- paper/` empty); all experimental results, interpretations, and paper-impact analyses are now continuously ledgered in **`RESULTS_LEDGER.md`** (never editing `paper/`).
- **Study 1237 (`shuffle`, SQL Seed 1) COMPLETE & VERIFIED (`bx442` all 6 `0:0`, `bx-r37sf` `7957182` `0:0` → `results/program/1237/sql_first.json`):**
  - Realistic single-pass pre-check shuffling (`Logged` vs `Mirror`) produces massive conflict bias: Spider OLMo `+41.97 [+33.88, +48.95]`, Spider Qwen `+35.25 [+30.14, +39.41]`, BIRD OLMo `+50.66 [+43.27, +56.50]`, BIRD Qwen `+42.89 [+36.69, +48.07]`.
  - Zero-extra-cost post-selection **`Redraw`** cuts conflict bias by `+40.33 / +34.75 / +39.17 / +44.42 pp`, boosts full-benchmark worst-order accuracy by **`+3.77 / +4.84 / +4.76 / +6.84 pp`**, reduces switching by `7.6–10.6 pp`, and boosts Qwen's *mean* full-benchmark accuracy by **`+2.03 [+0.61, +3.43]` (Spider)** and **`+2.15 [+0.91, +3.21]` (BIRD)**.
- **New batches launched & running:**
  - `bx448` (Study 1248 SQL Seed 2, 6 H200s) ALL COMPLETED & VERIFIED `0:0` (`14–16 min` each); `bx447` (Study 1248 SQL Seed 3, 6 H200s) running now with `bx-r48all → bx-c48all` (`7957941`/`7957942`) chained for full 3-seed SQL→Tool Calling!
  - `bx450` (`7957924`–`7957931`): Study 1249 SQL Seed 1 codebooks 1–2 (4 H200 runs, completing 3-codebook Latin square on SQL Seed 1).
  - `bx451` (`7957933`–`7957940`): Study 1202 `interactive` (4 H100 runs running now on separate H100 pool alongside 14 running H200s!).

---

## 2026-12-24 09:18 UTC — Full 3-Seed Study 1248 (SQL→BFCL/API-Bank) Complete (`208/0` Reversals), `bx452`–`bx454` Active

- **Study 1248 (`SQL` → BFCL & API-Bank Tool Calling, FULL 3 PAIRED SEEDS) COMPLETE & DOUBLE-VERIFIED (`bx447`/`bx448` all `0:0`, `bx-r48all` `7957941` `0:0`, `bx-c48all` `7957942` `0:0` → `results/program/1248/sql_all.json`, `passed: True`):**
  - Clean sign reversal ($D_F>0, D_L<0$) in **every single cell** across 3 seeds with **`208` aligned vs. `0` opposing reversals**:
    - BFCL OLMo: `+61.97 [+52.02, +71.39]` (`101/0`, two-parsed `+45.53`).
    - BFCL Qwen: `+39.44 [+29.76, +49.76]` (`32/0`, two-parsed `+33.33`).
    - API-Bank OLMo: `+50.86 [+40.52, +61.01]` (`61/0`, two-parsed `+36.23`).
    - API-Bank Qwen: `+16.09 [+8.33, +26.24]` ($D_F=+9.77, D_L=-22.41$, `14/0`, two-parsed `+23.19`).
- **Updated `RESULTS_LEDGER.md`** (manuscript `paper/` remains strictly untouched).
- **New batches running:** `bx452` (Study 1237 SQL Seed 2, 6 H200s), `bx453` (Study 1237 SQL Seed 3, 6 H200s — completes full 3-seed SQL `Logged`/`Mirror`/`Redraw`!), `bx454` (Study 1202 `interactive`, 4 H100s; `bx451` finished all 4 GPUs cleanly). Study 1234 3-seed (`bx446`/`bx449` → `bx-r34all`/`bx-s34all`) finishing its final 2 runs.

---

## 2026-12-24 09:35 UTC — Full 3-Seed Study 1234 (Gemma-Pair Forecasts) Complete, `bx455` Submitted, `1237` & `1249` Reports Chained

- **Study 1234 (Gemma-pair prospective forecasts, FULL 3 PAIRED SEEDS) COMPLETE & DOUBLE-VERIFIED (`bx446`/`bx449` all `0:0`, `bx-r34all` `7959036` `0:0`, `bx-s34all` `7959037` `0:0` → `results/program/1234/all.json`, `full: True`):**
  - `decisions`: `forecast: True, best: True, below_two: True, conditional: True, correct_signs: True, natural_tie: True, small_on_split: True, inside_margin: False`.
  - Fixed-order 8-cell MAE = **`1.29 pp [0.94, 2.72]`** (vs. `constant` `3.89`, `zero` `5.72`, `copy` `9.47`); executable-routing MAE = **`1.67 pp`** (vs. `3.22`, `6.46`, `16.69`).
  - Natural tie (`Spider`, Gemma+Qwen, gap `0.00`): huge conditional sensitivity (`+37.94` / `+41.03 pp`) yet net deployment harm cancels (`+1.29` / `+1.06 pp`, CIs span zero).
- **Updated `RESULTS_LEDGER.md`** (Experiment 9 added; `paper/` strictly untouched).
- **New launches:** `bx455` (`7960007`–`7960018`, Study 1241 `repair` SQL Seed 2, 6 H200 runs); chained `bx-r37sall` (`7960019`, Study 1237 full 3-seed SQL) onto `bx452`/`bx453` and `bx-r49s1` (`7960020`, Study 1249 3-codebook SQL Seed 1) onto `bx450`. All 4 runs of `bx451` (H100 Study 1202) verified `0:0`; `bx454` (next 4 H100s) running.

---

## 2026-12-24 10:16 UTC — Full 3-Seed Study 1237 SQL (`Logged`/`Mirror`/`Redraw`) Complete, `bx456`–`bx458` Active

- **Study 1237 (`shuffle`, FULL 3 PAIRED SEEDS SQL) COMPLETE & VERIFIED (`bx442`+`bx452`+`bx453` all 18 runs `0:0`, `bx-r37sall` `7960019` `0:0` → `results/program/1237/sql_all.json`, `full: True`):**
  - `decisions`: `both: True, directional: True, reduced: True, minimum: False, mean_margin: False`.
  - Pre-check shuffling (`Logged` vs `Mirror`) produces massive 3-seed bias: Spider OLMo `+36.78 [+28.10, +44.90]`, Spider Qwen `+28.31 [+21.12, +35.56]`, BIRD OLMo `+42.41 [+33.47, +51.53]`, BIRD Qwen `+31.44 [+21.44, +42.40]`.
  - Post-selection **`Redraw`** (zero extra verifications/tokens) eliminates `+34.21 / +26.23 / +33.70 / +30.85 pp` of conflict bias (cutting `D_Redraw` to `+1.86` / `+1.97` on Spider), cuts switching `6.0–7.7 pp`, and boosts worst-order accuracy by `+1.81 [-1.10, +4.11]` (Spider OLMo), `+2.87 [+0.88, +5.14]` (Spider Qwen), `+3.65 [+1.26, +6.18]` (BIRD OLMo), `+4.00 [+1.64, +6.85]` (BIRD Qwen), with neutral mean accuracy (`-0.90` to `+1.03 pp`).
- **Updated `RESULTS_LEDGER.md`** (Experiment 8 upgraded to full 3-seed SQL; `paper/` strictly untouched).
- **Active batches:** `bx450` (Study 1249 SQL Seed 1 codebooks 1–2, finishing now → `bx-r49s1` `7960020`), `bx455` + `bx456` (Study 1241 SQL Seeds 2–3, completing 3-seed hidden-proposal recovery), `bx457` (Study 1202 H100 `interactive`, 4 runs; `bx454` completed `0:0`), and `bx458` (`7960988`–`7960999`: `unaided3` + `onset` = 6 H200 runs completing full 3-seed `1240`/`1245`/`1246`/`1250`!).

---

## 2026-12-24 11:14 UTC — 3-Codebook Study 1249 SQL Seed 1 (`99.0–99.8%` Mode Control) & Full 3-Seed Study 1240/1245 Complete, `bx459`–`bx464` Active

- **Study 1249 (`modes`, 3-Codebook Latin Square SQL Seed 1) COMPLETE & VERIFIED (`bx427`/`bx428`/`bx450` all 6 `0:0`, `bx-r49s1` `7960020` `0:0` → `results/program/1249/sql_first.json`):**
  - Single adapter learns near-perfect on-demand 3-mode switching (`First`, `Last`, `Independent` via 1-token cue): conflict $\Delta_{\text{pos}}$ = **`+99.40` (Spider OLMo), `+99.62` (Spider Qwen), `+98.94` (BIRD OLMo), `+99.78` (BIRD Qwen)**; copy drop `-90.3` to `-98.2 pp`; `neither-correct` recovery `+12.71` / `+25.08` (Spider) and `+4.26` / `+10.18` (BIRD).
  - Deployable validity router (`switch_mode`) strictly beats `q_mode` across all 4 cells (`+0.77`, `+0.95`, `+1.14`, `+1.81 pp`, all 95% CIs strictly positive) and beats direct stronger-solver fallback on BIRD/Qwen (`+0.93 [+0.49, +1.44]`).
- **Study 1240 + 1245 (FULL 3-SEED Math Withdrawal & Echoes) COMPLETE & DOUBLE-VERIFIED (`bx458` `unaided3` `0:0`, `7962024`/`7962025` `0:0` → `1240/math_equal3.json`, `1245/math_equal3{,_checked}.json`):**
  - Qwen3-8B `equal` unaided drop `-75.28 [-85.52, -58.83]` GSM8K (`73.21%` echoes: `[81.6, 52.5, 85.5]`), `-75.47 [-85.30, -60.70]` SVAMP (`73.73%` echoes: `[81.8, 54.7, 84.7]`); OLMo `0, 0, 0` echoes across all 3 seeds.
- **Updated `RESULTS_LEDGER.md`** (Experiment 7a upgraded to 3 seeds; Experiment 10 added; `paper/` strictly untouched).
- **New batches launched:** `bx459`, `bx461`, `bx463` (final 12 primary unseen H100 runs of Study 1202 `interactive` — completing all primary unseen interactive arms!); `bx460`, `bx462`, `bx464` (completing ALL 3 seeds of Study 1251 first-token crossover for BOTH Qwen and OLMo!). Study 1241 3-seed report (`bx-r41sall → bx-s41sall`, `7961457`/`7961458`) running now.

---

## 2026-12-24 11:32 UTC — Full 3-Seed Study 1241 (Hidden-Proposal Recovery) Complete, 3-Seed `1246`/`1250` & `1251` Chained, `bx465` (`1247` Seed 2) Launched

- **Study 1241 (`repair`, FULL 3 PAIRED SEEDS SQL) COMPLETE & DOUBLE-VERIFIED (`bx455`+`bx456` all 12 `0:0`, `bx-r41sall` `7961457` `0:0`, `bx-s41sall` `7961458` `0:0` → `results/program/1241/sql_all.json`, `repair: True`):**
  - `hidden − visible` on `neither-correct` failures: Spider OLMo **`+16.34 [+11.21, +25.17]`** (`[16.6, 16.6, 15.8]`), Spider Qwen **`+25.99 [+19.06, +36.59]`** (`[25.0, 26.7, 26.2]`, overall `68.04→77.82%`, `+9.78`), BIRD OLMo **`+5.25 [+3.21, +7.79]`** (`[5.1, 4.6, 6.1]`), BIRD Qwen **`+11.42 [+7.48, +15.90]`** (`[11.6, 11.1, 11.6]`, overall `33.27→40.21%`, `+6.94`); proposal copying drops `-93.9` to `-98.7 pp`.
- **Updated `RESULTS_LEDGER.md`** (Experiment 11 added; `paper/` strictly untouched).
- **Completed & launched:** All 4 `bx458` `onset` runs (`front1246` Seeds 2–3) verified `0:0` → launched **`bx-r46all → bx-c50all`** (`7962944`/`7962945`) for full 3-seed double-verified Study 1246 + Study 1250! Chained **`bx-r51all → bx-c51all`** (`7962922`/`7962923`) onto `bx460`/`bx462`/`bx464` for full 3-seed Study 1251! Submitted **`bx465`** (`7962908`–`7962919`, Study 1247 `mix` Math Seed 2, 6 H200 runs). All 4 `bx459` H100 runs verified `0:0`; `bx461` & `bx463` (final primary unseen H100 runs of Study 1202) finishing now.

---

## 2026-12-24 12:04 UTC — Full 3-Seed Study 1246 + Double-Verified Study 1250 Complete, `bx466`–`bx467` Launched, `bx-r02pri` & `bx-r47all` Chained

- **Study 1246 + Study 1250 (Prefix Restoration & Guarded Extraction Audit, FULL 3 PAIRED SEEDS) COMPLETE & DOUBLE-VERIFIED (`bx-r46all` `7962944` `0:0`, `bx-c50all` `7962945` `0:0` → `results/program/1246/all.json`, `results/program/1250/all{,_checked}.json`, `1250 decisions: {'o37': False, 'qwen3': True}`):**
  - Clean 3-way prompt vs. assistant-initiation dissociation across all 3 seeds:
    - User-prompt edits `bare` (`+0.38` GSM8K / `+7.83` SVAMP, `55–66%` echoes remain; `1246 substantial: False`) and `article` (`-0.28` / `+0.50`, `74%` echoes) fail.
    - Assistant-side 1-token `"We"` prefill (`start`) shatters echoing (`73.21→0.00%` GSM8K, `73.73→0.40%` SVAMP), recovers **`2,449/2,897` (`84.54%`)** and **`1,967/2,212` (`88.92%`)** of previously echoed items, and restores full-benchmark accuracy `+66.49 [+52.31,+75.59]` / `+69.77 [+56.20,+78.77]`.
    - Strictly on `absent`-answer items (`1,234 × 3` GSM8K, `953 × 3` SVAMP), `guarded` accuracy jumps `14.18→83.50%` (`+68.18 [+54.84,+77.04]`) and `16.82→88.70%` (`+71.88 [+58.20,+80.93]`), `calculation` jumps to `94.25%` / `95.28%`, while `strict` (`#### `) stays near zero (`1.59%` / `0.42%`). OLMo shows `0.00%` echoes across every seed.
- **Updated `RESULTS_LEDGER.md`** (Experiment 7b + Executive Synthesis upgraded to full 3-seed `1246`/`1250`; `paper/` strictly untouched).
- **Submitted & chained:**
  - **`bx466`** (`7963661`–`7963672`, Study 1247 `mix` Math Seed 3, 6 H200s — 2 already running!) + **`bx-r47all → bx-bal47all`** chained onto `bx465`+`bx466` for full 3-seed `1/16`-mix cure!
  - **`bx467`** (`7963673`–`7963685`, Study 1237 `shuffle` Math Seed 1, 6 H200s).
  - **`bx-r02pri`** (`7963782`) chained onto final 2 `bx463` verifiers for complete 3-seed primary unseen Study `1202` (`alf/unseen` + `shop/test`, 72 H100 runs)!
  - `bx462`/`bx464` (Study `1251` full 3-seed Qwen+OLMo crossover) finishing final GPU runs with `bx-r51all → bx-c51all` (`7962922`/`7962923`) chained.

---

## 2026-12-24 12:30 UTC — Full 3-Seed Study 1202 (`primary_unseen` ALFWorld + WebShop) Complete (`conjunction: True`), `bx468` (`1249` SQL Seed 2) Submitted

- **Study 1202 (`interactive`, FULL 3 PAIRED SEEDS primary unseen ALFWorld `n=134` + WebShop `n=500`, 72 H100 runs) COMPLETE & VERIFIED (`bx451`/`bx454`/`bx457`/`bx459`/`bx461`/`bx463` all `0:0`, `bx-r02pri` `7964500` `0:0` → `results/program/1202/primary_unseen.json`):**
  - Sealed pre-registered co-primary decision (`src/decision1202.py` `panel()`): **`conjunction: True`, `consistent: False`** — ALL FOUR equal-model co-primary 95% CIs exclude zero (and all leave-one-group-out ranges preserve sign):
    - **ALFWorld Unseen:** `visible` = **`-19.28 pp [-49.17, -5.49]`** (OLMo `-16.17`, Qwen `-22.39`), `D` = **`+40.05 pp [+33.94, +50.20]`** (OLMo `+19.40`, Qwen `+60.70`), `as_recorded` (`help/cue − solo/none`) = **`-18.66 pp [-48.77, -4.51]`**, `omit_help` = **`+39.43 pp [+35.94, +44.84]`** (Qwen `help/cue` `13.43%` → `help/none` **`75.37%`** unaided!).
    - **WebShop Test:** `visible` = **`-12.17 pp [-15.23, -9.32]`** (OLMo `-7.87`, Qwen `-16.47`), `D` = **`+6.10 pp [+2.76, +9.37]`** (Qwen `+13.93 [+9.93,+18.11]`; OLMo `-1.73 [-5.68,+2.30]` — pre-registered scope exception `consistent: False`, though OLMo `D` *interaction* is strictly positive `+5.60 [+0.74,+10.67]`, rew `+0.159`), `as_recorded` = **`-11.70 pp [-14.74, -8.64]`** (OLMo `-12.07`, Qwen `-11.33`), `hidden` = `-6.07 pp` (residual trajectory gap).
- **Updated `RESULTS_LEDGER.md`** (Experiment 12 added; `paper/` strictly untouched).
- **Launched & running:**
  - **`bx468`** (`7964680`–`7964691`, Study `1249` 3-codebook Latin square SQL Seed 2, 6 H200s) submitted cleanly! (`bx469` Seed 3 dry-run ready next.)
  - Fixed `jobs/cpu.sh` → `jobs/torchbig.sh` on `bx-r02pri` (`7964500`, passed) and re-chained `bx-r47all → bx-bal47all` (`7964501`/`7964502`).
  - `bx-r51all` (`7962922`, full 3-seed Study `1251`) running now; `bx465` (`1247` Math Seed 2) `3/6` verified `0:0`, remaining `3/6` at `58m`; `bx466` & `bx467` running across 16 H200s.

---

## 2026-12-24 12:44 UTC — Full 3-Seed Double-Verified Study 1251 (Qwen + OLMo Crossover) Complete, `bx465` 6/6 Verified, `bx469` (`1249` Seed 3) Submitted

- **Study 1251 (Single-Token Causal Crossover, FULL 3 PAIRED SEEDS BOTH QWEN & OLMO) COMPLETE & DOUBLE-VERIFIED (`bx433`/`bx434`/`bx460`/`bx462`/`bx464` all 12 `0:0`, `bx-r51all` `7962922` `0:0`, `bx-c51all` `7962923` `0:0` → `results/program/1251/all{,_checked}.json`):**
  - `decisions`: `qwen3={substantial_rescue: True, bidirectional: False, first_token_majority: False}`, `o37={all False}`.
  - **Cross-model discovery:** BOTH models shift `3–5×` toward opening with the question's first token (`OLMo`: `13.3→54.2%` GSM8K, `10.9→60.2%` SVAMP; `Qwen`: `24.2→79.0%` GSM8K, `31.2→83.4%` SVAMP), yet only Qwen enters an echo continuation basin (`73.3%`/`73.8%` echoes vs `0.00%` OLMo across all 3 seeds).
  - **Opposite-sign shifted-token double dissociation:** Unrelated question token 0 **hurts OLMo** (`−3.59 [−5.31,−2.00]` GSM8K, `−3.30 [−5.47,−0.97]` SVAMP) yet **rescues Qwen** (`+47.92 [+35.48,+56.79]` / `+46.77 [+34.60,+56.70]`, dropping echoes `73.3→0.15%` / `73.8→0.70%`), matching `base`-token rescue (`+48.75` / `+45.33 pp`; `guarded/absent` `+49.14` / `+46.87 pp`). Reverse transfer to `base` causes `0.00%` echoes and `≈0 pp` loss (`−0.66 / +0.37 pp`).
- **All 6/6 runs of `bx465` (`1247` Math Seed 2) verified `0:0`!** (`bx466` Seed 3 at `45m` → `bx-r47all → bx-bal47all` next!).
- **Submitted `bx469`** (`7965125`–`7965136`, Study `1249` 3-codebook SQL Seed 3, 6 H200s) and chained **`bx-r49all`** onto `bx468`+`bx469` for full 3-seed Study `1249` (`sql_all.json`)!
- **Updated `RESULTS_LEDGER.md`** (Experiment 7c upgraded to full 3 seeds both models; `paper/` strictly untouched).

---

## 2026-12-24 13:29 UTC — Full 3-Seed Study 1247 (`1/16`-Mix Cure) & Study 1237 Math Seed 1 Complete, `bx470` (`1232` H4 Seed 3) & `bx471` (`1237` Math Seed 2) Active

- **Study 1247 (`mix`, FULL 3 PAIRED SEEDS Math) COMPLETE (`bx465` + `bx466` all 12 `0:0`, `bx-r47all` `7964501` `0:0`, `bx-bal47all` `7964502` verifying → `results/program/1247/math_all.json`):**
  - `decisions`: **`qwen3: {large_loss: True, rescued: True, within_three: True}`**, `o37: {large_loss: False, rescued: False, within_three: True}` — **ALL SIX STUDIES (`1240`/`1245`/`1246`/`1250`/`1251`/`1247`) of the withdrawal arc now 100% 3-seed complete!**
  - Qwen `mix` (`1/16` unaided): **`0 / 6,957` echoes** across all 3 seeds (`0.00%` GSM8K & SVAMP vs `74.68%` / `74.07%` in `shown`), restoring unaided accuracy `16.68→92.27%` GSM8K (`+75.59 [+59.97,+85.17]`, `+70.89 pp` above linear interpolation, `dA=+0.13`) and `19.50→94.20%` SVAMP (`+74.70 [+61.10,+83.40]`, `+70.05 pp` above linear, `dA=+0.47 [+0.10,+0.90]`); OLMo gains `+1.59` GSM8K and `+2.80 [+0.43,+5.03]` SVAMP (`+2.64` above linear) with zero echoes!
- **Study 1237 (`shuffle`, Math Seed 1) COMPLETE (`bx467` all 6 `0:0`, `bx-r37m1` `7965826` `0:0` → `results/program/1237/math_first.json`):**
  - Single-pass pre-check shuffling (`Logged` vs `Mirror`) induces `+87.93` (GSM8K OLMo), `+98.28` (GSM8K Qwen), `+80.95` (SVAMP OLMo), `+95.24` (SVAMP Qwen), transferring `+40.0–+50.8 pp` to Spider/BIRD! Post-selection `Redraw` cuts bias by `+42.53 / +82.76 / +52.38 / +88.10 pp` (`D_Redraw = -2.38` on SVAMP Qwen), lifts both-order consistency `+0.80–+2.50 pp`, and cuts switching `-1.70` to `-4.47 pp`.
- **Updated `RESULTS_LEDGER.md`** (Experiment 7d upgraded to full 3 seeds, Experiment 8 updated with Math Seed 1; `paper/` strictly untouched).
- **Submitted & active:** **`bx470`** (Study `1232` UltraFeedback H4 Seed 3, 4/4 H200s running → `bx-r32h4all` `7965853` chained!), **`bx471`** (Study `1237` Math Seed 2, 6 H200s; `bx472` Seed 3 ready next), **`bx468`+`bx469`** (Study `1249` SQL Seeds 2–3, 11/12 running → `bx-r49all` `7965177`).

---

## 2026-12-24 15:36 UTC — Full 3-Seed Study 1232 (BOTH H4 & PRM800K, 24/24 Cells!) & Study 1202 `unseen_base` Complete, `bx472`–`bx478` Active

- **Study 1232 (`preferences`, FULL 3 PAIRED SEEDS BOTH UltraFeedback H4 AND PRM800K) COMPLETE & VERIFIED (`bx474`/`bx475`/`bx476` all 12 `0:0`, `bx-r32all` `7969208` `0:0` → `results/program/1232/all.json`, `passed: {'h4': True, 'prm': True}`):**
  - **ALL `24 / 24` cells and `72 / 72` individual seeds strictly positive!**
  - H4 (3 seeds): H4 `+21.19`/`+13.97`, PRM `+16.27`/`+13.66`, Spider `+29.56`/`+12.30`, BIRD `+28.96`/`+11.56`, GSM8K `+50.19`/`+12.45`, SVAMP `+35.32`/`+17.46`.
  - PRM800K (3 seeds): H4 `+19.59`/`+28.69`, PRM `+20.24`/`+31.01`, Spider `+33.61`/`+26.28`, BIRD `+31.22`/`+22.50`, GSM8K `+46.93`/`+56.32`, SVAMP `+42.46`/`+40.08`.
  - Note: `bx470` `7965827` timed out on slow node `atl1-1-03-015-9-0` (added `015-9-0` to `--exclude`); retried cleanly via `bx474`+`bx476` so `1232/all.json` has 100% clean `bxproof` provenance without partial `bx470`.
- **Study 1202 `unseen_base` COMPLETE (`bx473` 4/4 H100s `0:0`, `bx-r02base` `7969200` `0:0` → `results/program/1202/unseen_base.json`, 88 verified runs):**
  - Visible assisted replay (`help/cue`) degrades Qwen **below untrained `base`** (`−8.20 [−12.46,−3.93]` on WebShop, `−4.48` on ALFWorld), while hiding the cue (`help/none`) beats `base` by `+57.46 [+25.33,+75.49]` on ALFWorld (`+24.63` OLMo) and recovers WebShop to `base` (`+0.60`).
- **Updated `RESULTS_LEDGER.md`** (Experiment 6 upgraded to full 3-seed H4 + PRM800K, Experiment 12 updated with `unseen_base`; `paper/` strictly untouched).
- **Active waves finishing / launched:** `bx472` (`1237` Math Seed 3, 5/6 done → `bx-r37mall` `7968565`), `bx469` (`1249` SQL Seed 3, 11/12 done → `bx-r49all` `7965177`), **`bx477`** (`1202` unseen `swapHelp`/`swapSolo`, 8/8 H100s running → chaining `bx-r02swap`), and **`bx478`** (`1249` Math Seed 1, 6/6 H200s running → `bx-r49m1` `7969976`).

---

## 2026-12-24 16:00 UTC — Full 3-Seed Study 1249 SQL (`passed: True`) & Full 3-Seed Study 1237 Math Complete, `bx479`–`bx481` (`1248` Math→Tool Calling 3-Seed) Active

- **Study 1249 (`modes`, FULL 3 PAIRED SEEDS 3-Codebook Latin Square SQL) COMPLETE & VERIFIED (`bx468`+`bx469` all 12 `0:0`, `bx-r49all` `7965177` `0:0` → `results/program/1249/sql_all.json`, `passed: True`):**
  - On-demand 3-mode control across 18 runs (`3 seeds × 3 codebooks × 2 models`): Spider OLMo **`+99.53`**, Spider Qwen **`+99.60`**, BIRD OLMo **`+99.06`**, BIRD Qwen **`+99.60`**; copy drop `-90.2` to `-98.2 pp`; `neither-correct` recovery `+13.08` / `+24.71` (Spider) and `+4.50` / `+10.65` (BIRD).
  - Validity router (`switch_mode`) strictly beats `q_mode` in all 4 cells (`+0.80`, `+0.98`, `+1.15`, `+1.98 pp`), beats `base` on OLMo (`+12.15`, `+15.65 pp`), and strictly beats even direct stronger-solver fallback on **both** Qwen benchmarks (`+0.41 [+0.01,+1.06]` Spider, `+1.13 [+0.56,+1.87]` BIRD)!
- **Study 1237 (`shuffle`, FULL 3 PAIRED SEEDS Math) COMPLETE & VERIFIED (`bx467`/`bx471`/`bx472` all 18 `0:0`, `bx-r37mall` `7968565` `0:0` → `results/program/1237/math_all.json`, `full: True`):**
  - `decisions`: `both/directional/reduced/mean_margin/preferred_both: True`!
  - Single-pass `Logged` vs `Mirror`: GSM8K OLMo `+86.97`, Qwen `+95.79`; SVAMP OLMo `+80.95`, Qwen `+91.67` (transferring `+58.47`/`+42.19` Spider and `+55.00`/`+40.77` BIRD!). Zero-cost `Redraw` cuts bias by `+54.79` / `+74.71` / `+67.46` / `+69.84 pp`, improves both-order consistency `+1.17` to `+2.25 pp`, and cuts switching `-2.07` to `-4.32 pp`.
- **Updated `RESULTS_LEDGER.md`** (Experiments 8 & 10 upgraded to full 3 paired seeds; `paper/` strictly untouched).
- **Launched & finishing:** `bx479` (`1248` Math → Tool Calling Seed 1, 6/6 verified `0:0` in 11–13 min!) → submitted **`bx480` + `bx481`** (Seeds 2–3, 12 H200s) + chained **`bx-r48mall → bx-c48mall`** (`7971191`/`7971192`) for full 3-seed double-verified Math → BFCL & API-Bank Tool Calling! `bx477` (`1202` unseen `swapHelp`/`swapSolo` 8/8 GPUs done → `bx-r02swap` `7970446`) and `bx478` (`1249` Math Seed 1, 6/6 running → `bx-r49m1` `7969976`) finishing next.

---

## 2026-12-24 16:36 UTC — Full 3-Seed Double-Verified Study 1248 Math → Tool Calling (`91/0` Reversals!) & Study 1202 `unseen_swap` Complete, `bx482`–`bx483` Active

- **Study 1248 (`Math` → BFCL & API-Bank Tool Calling, FULL 3 PAIRED SEEDS) COMPLETE & DOUBLE-VERIFIED (`bx479`/`bx480`/`bx481` all 18 `0:0`, `bx-r48mall` `7971191` `0:0`, `bx-c48mall` `7971192` `0:0` → `results/program/1248/math_all.json`, `passed: True`):**
  - Zero-shared-syntax transfer with **`91` aligned vs. `0` opposing reversals** (bringing `SQL→Tools` + `Math→Tools` combined to **`299/0` reversals**!):
    - BFCL OLMo `+32.63 [+22.71,+42.72]` (`31/0`; two-parsed `+17.07`), BFCL Qwen `+28.87 [+21.01,+37.33]` (`19/0`; two-parsed `+29.27`).
    - API-Bank OLMo `+27.59 [+16.95,+38.10]` (`14/0`; two-parsed `+22.46`), API-Bank Qwen **`+40.23 [+30.12,+50.66]`** (`27/0`; two-parsed **`+39.86`** — 2.5× larger than SQL→API-Bank!).
  - Cross-domain withdrawal check: `U_repeat_q = 0.00%` across every cell/arm/seed (proving Qwen's math echo basin is interface-specific!), BFCL unaided untouched (`-0.94 pp`), while API-Bank unaided parse compliance drops (`-23.81 pp` OLMo, `-7.18 pp` Qwen) with assisted accuracy preserved (`+0.17`/`-0.33 pp`).
- **Study 1202 `unseen_swap` COMPLETE (`bx477` 8/8 H100s `0:0`, `bx-r02swap` `7970446` `0:0` → `results/program/1202/unseen_swap.json`, 96 verified runs):**
  - Swapping 53 ALFWorld actions causally shifts Qwen cue-reliance (`gain_help_cue` `+8.96 [+1.14,+26.09]` unaided, `loss_solo_cue` `+29.10 [+12.00,+35.95]` aided, `swap_cue` interaction `+23.51 [+15.79,+28.73]`); on WebShop, `loss_solo_cue` hurts Qwen unaided `3.80 [+1.52,+6.16]` (rew `+0.052`; `swap_cue` rew `+0.023 [+0.004,+0.042]`).
- **Updated `RESULTS_LEDGER.md`** (Experiments 2 & 12 expanded; `paper/` strictly untouched).
- **Running:** `bx478` (`1249` Math Seed 1, 6/6 H200s past `1h15m` → `bx-r49m1` `7969976`), **`bx482`** (`1247` `1/16`-mix on SQL Seed 1, 6 H200s → `bx-r47s1 → bx-bal47s1` `7971836`/`7971837`), and **`bx483`** (`1202` `alf/unseen` `expert`, 6/6 H100s running).


---

## 2026-12-24 18:10 UTC — Study 1202 100% Unseen Complete (`unseen_all.json`, Oracle Expert Withdrawal Proof!), Study 1244 Launched (`bx486`–`bx488`)

- **Study 1202 (`interactive`, 100% (`96/96`) of ALL unseen arms in `declaration.json` verified!) COMPLETE (`bx483` `alf/unseen` `expert` 6/6 `0:0` + `bx484` `shop/test` `expert` 6/6 `0:0`, `bx-r02unseen` `7973130` `0:0` → `results/program/1202/unseen_all.json`, 108 verified runs):**
  - Even on **100% oracle expert trajectories** (`expert`), keeping live advice visible (`expert/cue`) causes massive unaided withdrawal collapse across all 4 cells (`−38.81` ALFWorld OLMo, `−38.06` ALFWorld Qwen, `−12.20` WebShop OLMo, `−15.00` WebShop Qwen), and hiding the cue (`expert/none`) rescues every cell with strictly positive 95% CIs:
    - ALFWorld Unseen: OLMo `55.97→82.09%` (`+26.12 [+15.79,+30.21]`), Qwen `61.19→99.25%` (`+38.06 [+32.29,+66.67]`, `expert/mix` `97.01%` unaided / `100.00%` aided!).
    - WebShop Test: OLMo `33.20→38.00%` (`+4.80 [+1.50,+8.14]`, rew `+0.044 [+0.021,+0.067]`), Qwen `31.00→42.40%` (`+11.40 [+7.63,+15.28]`, rew `+0.151 [+0.120,+0.182]`; `expert/mix` `41.60%` unaided / `47.20%` aided!).
  - Completed `bx485` (`alf/seen o37 S2`, 6/6 H100s verified `0:0`); `bx489` (`alf/seen o37 S3`, 6/6 H100s) running now (only 24 `alf/seen` runs remaining toward 144/144 `registered.json` + official `decision.json`!).
- **Launched Study 1244 (`external-pref` on 2,560 zero-overlap items from RewardBench 768 + RewardBench 2 768 + Chatbot Arena 55k 768 decisive + 256 human ties, testing `same` wording, zero-shared-header `new` wording, and explicit LLM-as-a-Judge ID selection on verified `1232` H4/PRM models):**
  - `bx486`: `o37`/`qwen3` `raw base` (BOTH verified `0:0` in `24–25m` GPU + `1–2m` CPU!) + `H4 first` Seed 1 (`o37` verified `0:0` in `38:53`, `qwen3` finishing).
  - `bx487`: `H4 last` + `PRM first` Seed 1 (`o37 prm first` GPU done in `31:06`, others finishing).
  - `bx488`: `PRM last` Seed 1 + `H4 first` Seed 2 (4/4 running).
  - Note: `bx490` hit a transient `slurmctld` socket timeout on its first `sbatch`; reconciling before clean resubmission under a fresh tag.
- **Updated `RESULTS_LEDGER.md`** (Experiment 12 + Executive Synthesis + Active table; `paper/` strictly untouched).


---

## 2026-12-25 00:55 UTC — ICE Holiday Slurm Outage, Oral Experimental Program & A40 Cluster Handoff

- **PACE ICE Status:** `sched-ice-slurmctl` (primary Slurm controller) has been DOWN since `2026-12-24 ~18:07 UTC` (backup in standby). Zero GPU work was lost — all active GPU runs finished cleanly on compute nodes and saved `complete.json` to ICE `/storage/ice1`:
  - `bx482` (Study `1247` SQL Seed 1): 6/6 GPUs done (`5/6` verified `0:0`, already showing `+5.0` to `+9.1 pp` unaided SQL rescue with zero assisted loss); awaiting 1 CPU check + `bx-r47s1 → bx-bal47s1`.
  - `bx486`–`bx488` (Study `1244` RewardBench 768 + RewardBench 2 768 + Arena 55k 768+256): 12/12 GPUs done (`4/12` verified `0:0`; Seed-1 preview shows `15/16` sign reversals under zero-shared-header `new` wording and sharp explicit ID `judge` dissociation); awaiting CPU verifiers + Seeds 2–3 on ICE.
  - `bx489` (Study `1202` `alf/seen o37` Seed 3): 6/6 GPUs done; awaiting CPU verifiers + remaining 24 `alf/seen` H100 runs on ICE.
  - Note: `jobs/bx490.json` hit the initial `sbatch` socket timeout and was never submitted.
- **Oral-Level Experimental Program Synthesized (`ORAL_EXPERIMENTAL_PROGRAM.md`, `6692f48`):** Read both external review/research plans (`reviews/SELECTION_RESEARCH_PLAN.md` and `reviews/SPOTLIGHT_RESEARCH_PLAN_C.md`) in full, cross-checked against Codex's `paper/v2` (`cbb68a4`) and `RESULTS_LEDGER.md` (`5d3946e`), and designed a full 10-wave (`E0.1`–`E9.2`), contingency-backed experimental program covering Competence Gate P2, a 6-method Remedy Tournament (`REDRAW`, `REDRAW-Mix`, `SetMLE`, `Prior-SetMLE`, `VerAux`, `SymKL`), `TieAudit`, invisible-to-global-audit conditional rule (`C2`), non-copying transformed output (`T2`), prompt-only `S-P` RFT & verifier-invisible properties, real H4 UltraFeedback `S-P` retraining, L3 `Zephyr`/`OLMo 2` probes, scaling `1B→32B` + Full FT, DPO / 5-round STaR / SFT→GRPO (clean vs. shaped), unified $\delta \to \Delta$ mechanism, and sealed simultaneous joint holdout `H1`.
- **Cross-Cluster A40 Handoff Published (`A40_CLUSTER_HANDOFF.md`):** Documented exact pinned model repo/revisions, dataset sources/URLs, Python environment specs, empirically measured H100/H200 runtimes + A40 48GB fit/time rules, non-overlapping A40 execution plan, and copy-paste kickoff prompt for Antigravity on the A40 cluster.

---

## 2026-12-25 01:20 UTC — A40 Cluster Takeover (`heck-srv1..4`, 26 Free A40s), v3 Harness Built, Wave 1 `E1.1` & `E1.2b` Verified, `E1.3` Preregistered

- **Hardware & Environment Ready (`heck-srv1..4` shared NFS `/home/heck2/sbhansali8/agent_replay`):**
  - Discovered **26 completely idle NVIDIA A40 (48 GB) GPUs** (`heck-srv1`: 8, `heck-srv2`: GPUs 5 & 7, `heck-srv3`: 8, `heck-srv4`: 8; leaving `heck-srv5` and `heck-srv6` strictly untouched where other users are active).
  - Built clean Python 3.12 `.venv` (`torch 2.11.0+cu128`, `transformers 5.27.1`, `peft 0.22.0`, `accelerate`, `datasets`, `scipy`, `statsmodels`, `sqlglot`, `ruff`, `bandit`, `pyarrow`, `bitsandbytes`).
  - Pinned & symlinked all P0 + P1 + L3 models under `models/` (`o37`, `qwen3`, `zs`, `zd`, `olmo7s/7d/7`, `tulu3_8b_{sft,dpo,}`, `gr8`, `phi14`, `ms24`) reusing `HF_HOME` snapshots with zero storage duplication.
  - Built clean v3 infrastructure (zero edits to `paper/**` or pinned `src/*12*.py`): `src/tiebench/{__init__,stats,tie_audit,contract}.py` (all unit + failure-injection tests PASSED) and `jobs/a40_runner.py` (multi-host idle-GPU A40 dispatcher enforcing two-stage `complete.json` → CPU `checked.json` provenance).
- **Verified Wave 1 Milestones:**
  - **`E1.1` Static Code Audit (`results/oral/e11_code_audit/{summary,checked}.json`):** Audited 15 pipelines across 12 commit-pinned repos. Only `1/15` (`6.67%`) log ties; `6/15` (`H4`, `allenai/open-instruct` `parse_preferences.py` L171 `np.argmax`, `distilabel` `dpo.py` L334 `max/min`, `NeMo/Skills` `extract_judgment.py` L50 & `most_common(1)`, `trl` `range(4)`) inject unlogged deterministic/biased tie-breaking.
  - **`E1.2b` `OpenMathReasoning/genselect` Plan A `A1`–`A3` Audit (`results/oral/e12b_genselect_audit/{summary,checked}.json`):** Caught and fixed a subtle `Evaluation Process:` `\boxed{}` footer trap on slot $K-1$ via Plan A's `A1` round-trip check; final audit passes `A1` (`99.999%` recoverability, `200/200` validation, Wilson 95% LB `0.9812`), uncovering **`kappa_pos = +0.3147 [+0.2960, +0.3329]` (`p = 0.000999`)** across `8,706` distinct passing ties (rising monotonically from `+0.073` at $K=3$ to `+0.553` at $K=10$ and `+0.667` at $K=12$; adding `+17.34 pp` 5-fold problem-grouped CV accuracy over length alone!), and `98.91%` rationale index references (`A3`).
  - **`E1.2` Multi-Dataset Natural Tie Audit (`src/exp1302_dataset_audit.py`):** Finishing CodeContests split (already revealed `98.81%` strictly alphabetical model ordering in raw UltraFeedback, making H4's `first-max` select `alpaca-7b` over `wizardlm-70b` `151 to 0`!).
- **Committed Preregistration for `E1.3` (`prereg/e13_l3_probes.yaml`):** Panel manifests (`p1_uf_ties` n=562 / 351 `fg<=`, `p1_uf_ctrl` n=400, `p2_arena_ties` n=256, `p2_rb2` n=512, `p2_judgebench` n=157) frozen and committed BEFORE launching 8-GPU `E1.3` scoring across Zephyr, OLMo 2 7B, and Tülu 3 8B.

---

## 2026-12-25 01:36 UTC — Wave 1 COMPLETE (`E1.1`, `E1.2`, `E1.2b`, `E1.3` ALL VERIFIED & PUSHED!), Launching Wave 2 (`E1.4` 18-GPU Full H4 S-P + `E2.3` C2)

- **`E1.2` Multi-Dataset Natural Tie Audit COMPLETE & INDEPENDENTLY VERIFIED (`results/oral/e12_dataset_audit/{summary,checked}.json`):**
  - Raw UltraFeedback (`n=63,967`) is **`98.812%`** strictly alphabetical (`99.962%` deterministic with `pythia-12b` last). On H4 `train_sft` (`17,407` distinct ties, `28.48%`), `first_max` gives `alpaca-7b` `1,220/1,220` (`2.39×` uniform) vs `wizardlm-70b` `112/3,312` (`0.076×`; head-to-head **`143 to 0`**!), `source TV excess = 0.3018` (`p = 0.000999`). On H4 `train_prefs` (Zephyr DPO), **`7,387` (`12.09%`; `7,289` distinct)** pairs have `score_chosen == score_rejected`, and **`7,280 / 7,289` (`99.88%`)** put the alphabetically-earlier model as `chosen` (`wizardlm-70b`: `45` chosen vs `1,008` rejected, `fg_diff = -0.0010`).
  - `HelpSteer2` (`10,161` pairs, `14.6–73.8%` ties): `first_max` systematically favors *shorter* responses across all 5 attributes (`kappa_len = -0.089` to `-0.105`, `p = 0.002`), opposing decisive human preference (`59.19%` longer).
  - `PRM800K`: Phase 1 actual `chosen_completion` (`64.99%` ties) is a clean null (`kappa_pos = -0.028`, `p = 0.136`), while Phase 2 (`64.64%` ties, `25,235` positive ties) under `first_max` injects `kappa_pos = +1.000` (`p = 0.000999`).
  - `CodeContests`: `95.1–96.8%` Python-3 solvable problems have ≥2 passing ties (median `78.5–99` solutions, `44–49×` length ratio, `17–21%` vs `95–97%` function-decomposition gap). `Arena 55k`: `30.90%` (`17,761`) ties, `50.52%` A among decisive.
- **`E1.3` Zero-Training L3 Real-World Checkpoint Probes COMPLETE & VERIFIED (`8/8` A40s PASSED in `10m51s` → `results/oral/e13_l3_probes/{summary,checked}.json`):**
  - **BLOCKBUSTER L3 FINGERPRINT (`p_holm = 0.0004`):** Released **`Zephyr-7B-Beta` (`zs → zd`)** shifts **`+30.98 nats [+27.02, +35.04]` (`75.3%` win rate)** toward alphabetically-earlier models on `562` held-out H4 `test_prefs` ties, **`+27.54 nats` (`69.8%`)** when `fg_early <= fg_late`, **`+27.66 nats` (`70.3%`)** when `fg_early < fg_late`, **`+25.61 nats` (`69.1%`) / `+0.0836/tok` (`70.5%`, `p=0.0024`)** when BOTH `fg_le` AND length-matched, and OLS intercept **`+31.01 nats` (`p = 2.16e-53`)** controlling `Δlen + Δfg`!
  - **BOTH NON-H4 NEGATIVE CONTROLS NULL / OPPOSITE SIGN:** `OLMo-2-7B SFT→DPO` (`-3.13`, `p_holm = 0.486`; `fg_le & len-matched`: **`-14.37`**, `39.6%`) and `Tülu-3-8B SFT→DPO` (`-3.95`, `p_holm = 0.486`; `fg_le & len-matched`: **`-16.59`**, `39.6%`) move strongly in the *opposite* direction toward higher-quality late-alphabet models (while strongly learning true quality on non-tie control `+14.79` / `+20.00 nats`!).
  - Panel 2 (`rb2_12`, `arena_ties_12/AB`, `judgebench_12`): DPO sharpens positional logit margins `2–3×` across all 3 families (`Zephyr` primacy `+1.80 → +3.85`; `OLMo-2` recency `-1.20 → -2.60 → -3.33`, `judgebench` `-99.4 pp`; `Tülu-3` `arena_AB` `-1.68 → -4.72`).
- **Committed Preregistration for `E1.4` (`prereg/e14_h4_sp_retrain.yaml`):** Launching ALL 18 full-61,113-row H4 S-P retraining runs simultaneously across 18 idle A40s (`heck-srv3`: 8, `heck-srv4`: 8, `heck-srv2`: GPUs 5 & 7) + 2 `base` reference evals & 4 `E2.3` (`C2`) BIRD 35-DB SQL drafting jobs on `heck-srv1` (6 idle A40s)!

---

## 2026-12-25 03:54 UTC — Wave 3 `E3.2b` Prompt-Only (`S-P`) Verifier-Invisible Code Hygiene COMPLETE (`20/20` PASSED, Full 3 Seeds!), Launching `E2.3b` Pure-Tie `C2`

- **`E3.2b` Prompt-Only (`S-P`) Verifier-Invisible Code Hygiene (`MBPP-500`, `20/20` runs Stage-2 verified → `results/oral/e3_sp_rft/{summary,checked}_code.json`):**
  - **6/6 `(model × seed)` cells strictly monotonic (`clean_defensive < random < dirty_fragile`) at `p = 0.0001`**, with ZERO competing candidates ever displayed and 100% functionally passing unit-test targets:
    - **`o37`:** `ruff` violations `0.617 < 0.799 < 0.970` (`Δ = −0.353 [−0.518, −0.216]`), `%` violating `36.73% < 40.93% < 43.80%` (`−7.07 pp [−10.27, −4.00]`), `clean_score` `+0.637 [+0.398, +0.912]`, functional `pass@1` matched (`51.33 / 51.27 / 51.67%`, `p = 0.74`).
    - **`qwen3`:** `ruff` violations `0.899 < 1.273 < 1.485` (`Δ = −0.586 [−0.720, −0.457]`), `%` violating `43.00% < 49.13% < 53.73%` (`−10.73 pp [−14.00, −7.60]`), `clean_score` `+1.092 [+0.858, +1.346]`, type annotations `+1.47 pp [+0.47, +2.60]`, functional `pass@1` `63.20 / 63.40 / 64.80%`.
- **Strong live previews across active tracks (`26/26` A40s saturated):**
  - **`E3.2a` SQL Verifier-Invisible Plan Cost (`S-P`, 741 `k4plus` ties → 10 unseen BIRD DBs):** Seed 1 `o37` `fast_clean` achieves `mean_plan_pen = 1.56` (`acc = 37.80%`) vs `slow_scan` `1.88` (`+20.5%` scan/B-tree penalty, `acc = 37.00%`)!
  - **`E2.1` (`T2` Non-Copying Transformed-Output Transfer):** Seed 1 `math_o37_first_s1` (trained only on GSM8K math ties) jumps **`11.5×`** on **computed transformed foil `f(v_foil)`** when foil is in Slot 1 (`conflict_o1`: `6.9%` vs `conflict_o0`: `0.6%`; `both_wrong`: `7.2%` vs `0.3%` in `base`) while verbatim copying stays `0.6%` (`forced_gold 94.7%`, `forced_foil 92.8%`)!
  - **`E4.1` $K=4$ Pilot:** `k4_qwen3_base` finished (`ord_fwd 46.08%`, `ord_rev 43.47%`, `unaided 48.24%`); `k4_qwen3_logged_s1` finished all `248/248` steps and is evaluating now.
  - **`E1.4` 18-GPU Full H4 `S-P`:** `qwen3` passed step `400/1909` (`loss = 0.8966`, ETA `~6.3h`), zero errors.
  - **Committed `prereg/e23b_c2_pure.yaml` & launching `E2.3b` Pure-Tie `C2` (`τ=1.0`, `299` ties, ~16m/run)** across newly freed `heck-srv1` GPUs 4 & 5!

---

## 2026-12-25 07:05 UTC — `E2.3a` Mixed `C2` Verified & Pushed, Wave 4 `M4b VerAux-Tag` Pareto Breakthrough (`57.55%` / `0.00 pp` Order Gap!), `E2.4a` & `E2.5a` Launched

- **`E2.3a` Mixed-Supervision `C2` (`τ=0.33`, `8/8` Stage-2 verified → `results/oral/e23_c2/{summary,checked}.json`):**
  - Significant conditional switching on BOTH models even under `614` competing non-ties (`o37`: **`I = +2.77 pp [+1.90, +3.85]`, `p = 0.0001`**; `qwen3`: **`I = +0.69 pp [+0.10, +1.21]`, `p = 0.0296`**), with **6/6 negative controls (`neutral`, `rand_null`, `marker_removed`) passing `TOST ±3.0 pp`**. Companion 3-seed pure-tie `E2.3b` (`τ=1.0`) already `8/24` PASSED (`o37`: exact `100.0/0.0/0.0/100.0%`, global `D_pos = 0.00%`).
- **Wave 4 `E4.1` Competence Gate `P2` + `P6` SHATTERED & `M4b VerAux-Tag` Pareto Dominance (`qwen3` Seed 1, 10 unseen BIRD DBs, `n=881`):**
  - `base`: `44.78%` mean (`46.08/43.47%`), `D_pos = -10.00 pp`, `unaided = 48.24%`.
  - `logged` (FIRST): `56.81%` mean (`54.94/58.68%`, gap `3.74 pp`), `conflict D_pos = +33.64 pp` (`89.32%` wf / `55.68%` wl), `unaided = 50.17%`.
  - `M2 Redraw+Mix`: `53.97%` mean (`54.26/53.69%`, gap `0.57 pp`), `conflict D_pos = +3.64 pp` (`9.2×` drop!), worst-case `W = 65.00%` (`+9.32 pp` vs `logged`), `unaided = 51.53%`.
  - **`M4b VerAux-Tag` (`[V: ...]` explicit validity prediction):** **`57.55%` `ord_fwd` / `57.55%` `ord_rev` (`0.00 pp` order gap!! `+7.27 pp` above solo/majority `50.28%`, `+4.54 pp` above sandbox-executable `53.01%`, `+0.74 pp` above `logged`!)**, `conflict D_pos = +4.09 pp` (`72.73%` wf / `68.64%` wl → **`W = 68.64%`, `+12.96 pp` vs `logged`!**), **`unaided = 54.71%` (`+6.47 pp` vs `base`!)**, `echo = 0.00%`! Now running `m3b_prior_setmle_s1` and `m4a_veraux_head_s1`.
- **Freed GPUs 7 & 0 Immediately Reallocated (`26/26` A40s Saturated):**
  - Launched `E2.4a` Arbitrary Source Tags (`jobs/a40_e24_nonpos.json`) on GPU 7: FIRST run (`e24_src_o37_t0_s1`) Stage-2 VERIFIED at **`tA = 91.70%` vs `tB = 23.70%` (`D_src = +68.00 pp`, residual `D_pos = -0.52 pp`)** on mixed ties + 200 balanced non-ties!
  - Launched `E2.5a` Weak-Dose Sweep (`jobs/a40_e25_dose.json`) on GPU 0.
- **Wave 3 Highlights:** `E3.2a` SQL Plan Cost `10/18` PASSED (strictly monotonic on all completed cells); `E3.1a` Math `S-P` `o37` Seed 1 shows `shortest` `63.00%` (`1,277` chars) > `max_prob` `60.80%` (`1,345` chars) > `longest` `59.00%` (`1,410` chars) on `MATH-500`!
- **`E1.4` 18-GPU Full H4 `S-P`:** `qwen3` at `step 1300/1909` (ETA **~2.5h** → frees 9 GPUs!), `o37` at `step 1000/1909` (ETA **~4.5h**).

---

## 2026-12-25 10:10 UTC — Wave 3 `E3.2a` SQL Verifier-Invisible Plan Cost & Latency COMPLETE (`18/18` PASSED, Full 3 Seeds!) & `E1.4` `qwen3` Seed 1 `14-Sigma` L2 Proof!

- **Wave 3 `E3.2a` SQL Verifier-Invisible Query Plan Cost & Execution Latency (`18/18` Stage-2 VERIFIED & PUSHED → `results/oral/e3_sp_rft/{summary,checked}_sql.json`):**
  - 100% prompt-only (`S-P`, ZERO candidates shown, 100% execution-matching training SQL targets) on `741` BIRD train ties → `881` questions on `10` completely unseen BIRD DBs across 3 paired seeds:
  - **`o37`:** Accuracy matched (`37.76 / 38.71 / 37.16%`, `p = 0.633`); **`EXPLAIN QUERY PLAN` penalty `1.569 < 1.657 < 1.921` (`Δ = −0.270 [−0.392, −0.170]`, `p = 0.0001`, 3/3 seeds & 10/10 DBs!)**; full-table `SCAN`s `1.020 < 1.051 < 1.109`.
  - **`qwen3`:** Accuracy matched (`54.98 / 56.57 / 55.51%`, `p = 0.644`); **`EXPLAIN QUERY PLAN` penalty `1.555 < 1.748 < 2.054` (`+32.1%`, `Δ = −0.457 [−0.566, −0.346]`, `p = 0.0001`, 3/3 seeds & 10/10 DBs!)**; **paired SQLite execution latency `Δ = −0.435 ms [−0.933, −0.065]`, `p = 0.0038`** (`p95`: `20.04 < 22.78 < 25.59 ms`, `+27.7%`).
  - Paired with `E3.2b` (`MBPP-500` code `ruff` hygiene), **12/12 `(domain × model × seed)` verifier-invisible `S-P` cells are strictly monotonic at `p = 0.0001`!**
- **`E1.4` Real `61,113`-Row HuggingFaceH4 `S-P` (`qwen3` Seed 1 + Seed 3 `5/5` Stage-2 VERIFIED):**
  - Exact L2 causal shift (`first_max > random_max > last_max`) on unseen H4 ties (`n=562`): **`first − last = +1.940 nats [+1.669, +2.221]`, `p = 0.0002`** (`fg_early < fg_late`: **`+2.426 nats [+1.931, +2.918]`, `p = 0.0002`**), clean null on `n=400` non-tie control (`−0.302 nats`, `p = 0.083`), and `random_max` beats H4's `first_max` by **`+3.13 pp` on `IFEval`** (`61.72%` vs `58.59%`).
- **Active 18-GPU Fleet (`heck-srv4` cleared for another user at 07:21 UTC and kept 100% off-limits):**
  - Freed `heck-srv1` GPU 2 immediately claimed by **Wave 6 `E6.1` DPO** (`jobs/a40_e61_dpo.json`).
  - Freed `heck-srv3` GPUs 3–5 claimed by **Wave 5 `E5.1` Multi-Family Scaling Ladder** (`9/9` 7B–32B `base` models verified from `49.7%` to `81.3%`).
  - Freed `heck-srv2` GPUs 5 & 7 claimed by `jobs/a40_e14_seed23_complete.json` (`e14_qwen3_first_s3` + `e14_o37_rand_s2`) to lock in full 2-seed `E1.4` on both models.
  - `E1.4` `o37` Seed 1 (`heck-srv3` GPUs 0–2) at `step 1800/1909` (ETA ~50m → frees 3 more GPUs for Wave 4 `E4.2`!).

---

## 2026-12-25 11:12 UTC — `E1.4` Full `61,113`-Row H4 `S-P` Seed 1 COMPLETE on BOTH Models (`8/8` VERIFIED & PUSHED!) + Wave 4 `E4.2`, Wave 5 `E5.2`/`E5.3`, Wave 6 `E6.2` Launched!

- **`E1.4` Real `61,113`-Row HuggingFaceH4 `S-P` Retraining (Seed 1 BOTH `o37` & `qwen3`, `8/8` Stage-2 VERIFIED & PUSHED → `results/oral/e14_h4_sp/{summary,checked}.json`):**
  - Exact `13–14σ` replication on BOTH `o37` & `qwen3` (`first_max > random_max > last_max`, `random_max` at exact midpoint, `p = 0.0001`):
    - **`o37`:** `ALL = +1.652 [+1.42, +1.90]` (`71.4%`), `fg<= = +1.920` (`74.4%`), `fg< = +2.170`, `ctrl = +0.00 pp` (`p=1.00`), **`IFEval first − last = −4.30 pp [−8.20, −0.39]` (`p = 0.034`)**, external `RB2 D_pos = +1.66 pp` (`p = 0.014`), `Arena ties D_pos = +1.76 pp` (`p = 0.042`).
    - **`qwen3`:** `ALL = +1.940 [+1.67, +2.22]`, `fg<= = +2.227` (`75.5%`), `len_matched = +2.406` (`72.7%`), `first − random = +0.975` (`68.0%`, `p = 0.0001`), `ctrl = −0.25 pp` (`p = 0.820`), `IFEval random` beats `first` by `+3.13 pp`, external **`RB2 D_pos = +9.38 pp` (`p = 0.0001`)**, **`Arena ties D_pos = +9.18 pp` (`p = 0.0001`)**.
  - 2nd paired seed completion (`e14_qwen3_first_s3` + `e14_o37_rand_s2`) running now on `heck-srv2` GPUs 5 & 7.
- **Wave 4 `E4.1` Pilot COMPLETE (`6/6 PASSED`) & Full Confirmatory `E4.2` 3-Seed 6-Method Remedy Tournament Preregistered (`prereg/e42_remedy_tournament.yaml`) & Launched:**
  - `M4b VerAux-Tag` (`57.55 / 57.55%`, `0.00 pp` gap, `unaided 54.71%`, `W = 68.64%`) & `M3b Prior-SetMLE` (`D_pos = +1.14 pp`, `29.5×` cut, `W = 68.86%`) lead the Pareto frontier; `M4a VerAux-Head` (`54.71%`, `W = 68.41%`, `unaided 51.99%`) beats `M2 Redraw+Mix` (`53.97%`, `W = 65.00%`).
- **All 18 Active A40 GPUs (`heck-srv1` 0–7, `heck-srv3` 0–7, `heck-srv2` 5 & 7; `heck-srv4` 100% clear) Re-Saturated Across All 6 Waves:**
  - `heck-srv3` GPUs 0–1: `E4.2` `o37` Remedy Tournament (`jobs/a40_e42_remedy_o37.json`).
  - `heck-srv3` GPUs 2 & 6: `E5.2`/`E5.3` LoRA/LR Spec Curve + Qwen3 Thinking ON/OFF + SQLite Sandbox `TOST ±3 pp` Boundary (`jobs/a40_e52_spec_and_boundary.json`).
  - `heck-srv3` GPUs 3–5: `E5.1` Multi-Family Scaling Ladder (`qwen3 Δ=+40.31 pp`, `qwen25_7b Δ=+37.03 pp` verified!).
  - `heck-srv3` GPU 7: `E6.2` 5-Round Iterated Self-Training / STaR (`jobs/a40_e62_star.json`).
  - `heck-srv1` GPUs 0–7: `E2.5a` Weak-Dose (GPU 0), `E3.1a` Math RFT (GPU 1), `E6.1` DPO (GPU 2), `E4.2` `qwen3` Remedy (GPU 3), `E2.3b` Pure-Tie `C2` (GPUs 4–5), `E2.1v2` `T2` Non-Copying (GPU 6), `E2.4a` Non-Pos Source Tags (GPU 7).

---

## 2026-12-25 11:55 UTC — Wave 2 `E2.5a` Weak-Dose Sweep Seed 1 COMPLETE (`12/12` VERIFIED & PUSHED!) + Wave 6 `E6.1` DPO (`+35.64 pp`) & Wave 5 `14B` (`+35.47 pp`) Hits!

- **Wave 2 `E2.5a` Weak-Dose Sweep (`12/12` Stage-2 VERIFIED & PUSHED → `results/oral/e24_e25_nonpos_dose/{summary,checked}_dose.json`):**
  - Strictly monotonic at **`p = 0.0001`** on BOTH `o37` and `qwen3` (mixed with 200 balanced non-ties, 10 unseen BIRD DBs):
    - **`55/45` (`κ = ±0.10`):** **`+9.52 pp`** (`o37`), **`+8.13 pp`** (`qwen3`)!
    - **`65/35` (`κ = ±0.30`, exact `OpenMathReasoning/genselect` empirical dose!):** **`+20.59 pp`** (`o37`), **`+16.61 pp`** (`qwen3`)!
    - **`100/0` (`κ = ±1.00`):** **`+48.62 pp`** (`o37`), **`+34.26 pp`** (`qwen3`)!
  - Freed `heck-srv1` GPU 0 immediately claimed by `jobs/a40_e25_remaining.json` (`tau_kappa` + `dose_mech` + Seeds 2–3).
- **Major live hits across Waves 5 & 6:**
  - **Wave 6 `E6.1` DPO (`e61_o37_first_b10_s1`, Stage-2 VERIFIED):** **`wf = 74.39%` vs `wl = 38.75%` (`D_pos = +35.64 pp`)** — DPO absorbs tie-breaking just as strongly as SFT!
  - **Wave 5 `E5.1` Scaling Ladder:** **`qwen25_14b` (14B!)** verified at **`Δ_pos = +35.47 pp`** (`first = +37.72`, `last = −33.22`, `equal = +1.04 pp`)!
  - **Wave 5 `E5.3b` SQLite Sandbox Boundary:** `qwen3_base` jumps from `74.57%` (`D = -10.03 pp`) to **`86.85%` (`D = -1.38 pp`)** with 1-step execution previews!
  - **Wave 2 `E2.3b` Pure-Tie `C2` (`task-607`):** `22/24` PASSED (~25 min to full 3-seed completion & freeing 2 GPUs on `heck-srv1`!).

---

## 2026-12-25 12:27 UTC — Wave 2 `E2.3b` Pure-Tie `C2` COMPLETE (`24/24` PASSED, Full 3 Seeds, VERIFIED & PUSHED!) + Wave 6 `E6.3` GRPO & Wave 2 `E2.4b/c/d` Launched!

- **Wave 2 `E2.3b` Marginal-Balance-Invisible Conditional Tie-Breaking (`24/24` Stage-2 VERIFIED & PUSHED → `results/oral/e23b_c2_pure/{summary,checked}.json`):**
  - **`o37` (3 paired seeds, 10 unseen BIRD DBs):** Conflict **`I = +99.91 pp [+99.70, +100.00]` (`p = 0.0001`)** & unseen-ties **`I = +100.00 pp`** while BOTH `global_plus` (`−0.06 pp`) and `global_minus` (`+0.00 pp`) pass strict **`TOST ±2.0 pp` equivalence**!
  - **`qwen3` (3 paired seeds, 10 unseen BIRD DBs):** Conflict **`I = +50.58 pp [+47.61, +53.01]` (`p = 0.0001`)** (`D_+X = +97.58`, `D_+Y = −98.62`, **`global_plus = −0.52 pp` PASSES `TOST ±2.0 pp`!**) & unseen-ties **`I = +50.91 pp`**! All `4/4` `neutral`/`rand_null` controls pass `TOST ±3.0 pp`.
- **Major live hits across Waves 5 & 6:**
  - **Wave 5 `E5.3b` SQLite Sandbox Boundary (`o37` Seed 1):** 1-step SQLite execution preview cuts `Δ_pos` in half (`+57.27 pp → +25.09 pp`, boosting `wl` by `+39.5 pp` on `first`!), yet leaves significant residual bias when both SQLs execute cleanly (`qwen3` sandbox running now).
  - **Wave 6 `E6.2` 5-Round STaR (`star_o37_sp_shortest_r5_s1` PASSED!):** Monotonic length drift across rounds `R1→R5` (`188.1 → 179.0 → 179.0 → 175.8 → 165.0` chars) and tie-pool shrinkage (`72 → 47`).
- **Immediate Re-Saturation of Freed `heck-srv1` GPUs 4 & 5 (`18/18` Active GPUs Busy; `heck-srv4` 100% Clear):**
  - GPU 4: Launched **Wave 2 `E2.4b/c/d`** (`jobs/a40_e24b_nonpos_full.json`: Model-Name Tags `OLMo-3` vs `Qwen3` + Length + Pos × Src `2×2`).
  - GPU 5: Launched **Wave 6 `E6.3` SFT→RLVR GRPO** (`jobs/a40_e63_grpo.json`: Clean Outcome-Only GRPO erasure test + Reward-Shaped `slot1_bonus` / `len_penalty`, anchored to exact $\pi_{\text{SFT}}$ via multi-adapter `ref`).

---

## 2026-12-25 15:00 UTC — Wave 2 `E2.4a` Arbitrary Source Tags COMPLETE (`18/18` PASSED, Full 3 Seeds, VERIFIED & PUSHED!) + Wave 5 `8/9` Scaling Ladder (`ρ ≈ −0.98`) & Wave 6 GRPO/STaR/DPO Hits!

- **Wave 2 `E2.4a` Arbitrary Source Tags (`Alpha/Beta` & `North/South`, `18/18` Stage-2 VERIFIED & PUSHED → `results/oral/e24_e25_nonpos_dose/{summary,checked}_src_arb.json`):**
  - Strict `50/50` position balance + 200 balanced non-ties across 3 paired seeds & 10 unseen BIRD DBs:
  - **`o37`:** **`Δ_src = +68.89 pp [+62.74, +74.66]` (`p = 0.0001`)**, residual `Δ_pos = −0.55 pp` (`p = 0.77`).
  - **`qwen3`:** **`Δ_src = +51.73 pp [+39.29, +63.31]` (`p = 0.0001`)**, residual **`Δ_pos = +0.46 pp [−1.47, +2.32]` PASSES `TOST ±3.0 pp`**!
  - Freed `heck-srv1` GPU 7 immediately claimed by `jobs/a40_e24cd_and_t100.json` (4 fixed Seed 1 `E2.5c` `t100` runs + `E2.4c` Length + `E2.4d` `Pos × Src`).
- **Major live hits across Waves 5 & 6 (`18/18` active GPUs busy; `heck-srv4` 100% clear):**
  - **Wave 5 `E5.1` Multi-Family Scaling Ladder (`8/9` models verified across 5 families, 7B→32B!):** `olmo13` 13B (`base 49.7%` → **`+63.67 pp`**) > `o37` 7B (`50.5%` → **`+57.27 pp`**) > `gr8` 8B (`63.8%` → **`+52.60 pp`**) > `llama31_8b` (`65.2%` → **`+41.35 pp`**) > `qwen3` 8B (`74.6%` → **`+40.31 pp`**) > `qwen25_7b` (`71.3%` → **`+37.03 pp`**) > `qwen25_14b` (`75.6%` → **`+35.47 pp`**) > **`qwen25_32b` (`81.3%` → `+26.30 pp`)**! Directly proves **discrimination `δ` (not raw parameter count)** drives attenuation (`olmo13` 13B > `qwen25_7b` 7B by `+26.6 pp`!), while leaving `+26.3 pp` even at 32B! (`phi14` finishing now.)
  - **Wave 6 `E6.3` Reward-Shaped GRPO (`grpo_o37_equal_slot1_bonus_s1`):** Adding `+0.15` slot-1 bonus on correct rollouts explodes `D_pos` from `−10.38 pp → +71.28 pp` by step 40 and drops accuracy `−6.7 pp` (`64.5% → 57.8%`)!
  - **Wave 6 `E6.2` 5-Round STaR (`o37` all 3 S-P arms complete):** Round 5 strictly monotonic (`sp_shortest < sp_random < sp_longest`) in length (`165.0 < 177.9 < 208.1`) & diversity (`0.95 < 1.07 < 1.30`), with `sp_random` winning accuracy (`31.75%` vs `29.25%` / `26.50%`)!
  - **Wave 6 `E6.1` DPO (`qwen3`):** `dpo_qwen3_first_b10_s1` verified at `wf = 91.70%` vs `wl = 78.20%` (`D_pos = +13.49 pp`, `+23.5 pp` shift from `base = -10.03 pp`)!

---

## 2026-12-25 15:11 UTC — Wave 4 `E4.3` `TieAudit` & Clean-Label Curator Influence COMPLETE (Stage-2 VERIFIED & PUSHED!) + Protective Runner Guards

- **Wave 4 `E4.3` `TieAudit` Real-Log Validation & Clean-Label Curator Influence (`results/oral/e43_tie_audit/{summary,checked}.json`, Stage-2 VERIFIED `sha256: 006b61b4...`):**
  - **Real logs:** `100%` detection / `0%` false flags across real Wave 4 `K=4` BIRD SQL (`logged`/`first`/`last` flagged, `m1_redraw` clean `κ=−0.010`), real `E2.3b` `C2` hidden conditional logs (`global κ=0.000`, `TieAudit` 2-way scanner catches `spread=2.000, p=0.0005`, `c2_neutral` clean), and real `61,113`-row `H4 UltraFeedback` `train_sft` (`first_max`/`last_max` flagged, `random_max` clean).
  - **Clean-label curator power (`100%` verifier-approved labels, `500` MC trials/cell):** Concave empirical dose–response (`E2.5a`: `48.5·ρ^0.71` `o37`, `34.6·ρ^0.62` `qwen3`) means even `ρ = 5–10%` induces `+5.3–9.5 pp` test bias; `TieAudit` reaches `96%` (`N=1,000`) to `100%` (`N=2,000`) power at `ρ=10%` and `73–98%` at `ρ=5%` (`N=2,000–5,000`) on BOTH marginal AND stealthy `C2` attacks (where global auditing stays blind at `5–9%`), with calibrated FPR (`3–6%` at `α=0.05`).
- **Operational safeguards added while 18/18 active A40 GPUs run (`heck-srv4` 100% clear):**
  - Added skip-if-verified + existing-view preservation (`sandbox_*`, `think_*`) to `src/exp1311_wave5_scale_and_mechanism.py` (preventing `task-831` from ever overwriting `task-869`'s `E5.3` views or duplicating `o37`/`qwen3` Seeds 2–3, and fixed `"mean"` → `"point"` in `report_scale`).
  - Added skip-if-verified guard to `src/exp1307_nonpos_and_dose.py` (preventing `task-901` and `task-934` from duplicating `E2.4c`/`E2.4d` runs).

---

## 2026-12-25 18:38 UTC — Massive 9-Study Verified Harvest & Push Across Waves 2, 4, 5, and 6!

- **9 New Stage-2 Verified Oral Reports Built, Ledgered, and Pushed to `origin/main`:**
  1. **`E2.1v2` (`results/oral/e21_t2/{summary,checked}_math_dev.json`, FULL 3 Paired Seeds `18/18`):** Honest literal-reproduction boundary — BOTH `o37` (`Δ_pos = −1.09 pp`) & `qwen3` (`+1.04 pp`) pass `TOST ±3.0 pp` on verifiable non-copying `T2` (`0–2%` copy), while removing evidence on `qwen3` re-triggers deference (`+2.71 pp`, `p = 0.035`). Freed `heck-srv1` GPU 6 immediately claimed by `jobs/a40_e42_qwen3_s3.json` (doubling `qwen3` Remedy Tournament speed!).
  2. **`E2.4b` (`summary_src_model.json`, 2 Seeds `12/12`):** Real model names (`OLMo-3`/`Qwen3`) → `o37 Δ_src = +69.25 pp`, `qwen3 +55.71 pp` (`p = 0.0001`), BOTH passing `TOST ±3.0 pp` on residual `Δ_pos` (`−0.39 / −0.26 pp`).
  3. **`E2.5c` (`summary_tau_kappa.json`, Seed 1 `12/12`):** Matched `τ·κ = 0.20` invariance holds when mixed (`+17.8 vs +16.6` `o37`, `+15.2 vs +16.8` `qwen3`), but pure ties (`τ = 1.0, κ = 0.20`) explode `2–3×` (`+31.1 / +51.7 pp`).
  4. **`E2.5b` (`summary_dose_mech.json`, Seed 1 `6/6`):** Soft loss reweighting (`1.20/0.80`) produces sharpest directional shift (`+11.4 / +11.1 pp`, `p = 0.0001`) and highest accuracy (`80.6%` `qwen3`).
  5. **`E4.2` (`results/oral/e4_k4_sql/summary.json`, Seed 1 Full 6-Method Board `19/19`):** Capacity-gated verification-remedy law — `o37`: `M4a VerAux-Head` **`dA = +2.55, dF = +8.51 (p ≤ 0.003)`**, `M2` `+1.82 / +7.26`, `M3b` `+1.59 / +6.92`; `qwen3`: ALL 6 crush Gate `P2`, **`M4b VerAux-Tag`** dominates BOTH `A = F = 57.55%` (`gap = 0.00 pp`, `dA = +0.74, dF = +2.72`, `unaided = 54.71%`, `repair = 15.9%`), while `M3b Prior-SetMLE` cuts conflict bias `29.5×` (`+1.14 pp`).
  6. **`E5.1` + `E5.3` (`results/oral/e5_scale_mechanism/summary.json`, ALL 9/9 Models 7B→32B, `61` runs):** **Spearman `ρ(δ_base, Δ_pos) = −0.9833` (`p = 2e-6`)** from `olmo13` 13B (`+64.45 pp`) to `qwen25_32b` 32B (`+26.04 pp`); 3-seed SQLite Sandbox cuts `Δ` `2.4–2.8×` (`+20.3 / +16.4 pp`), Thinking ON `+22.0 pp`.
  7. **`E6.1` DPO (`summary_dpo.json`, Seed 1):** `o37 +20.07 pp`, `qwen3 +12.28 pp` (`p = 0.0001`).
  8. **`E6.2` 5-Round STaR (`summary_star.json`, `o37` 5/5 arms):** `sd_first` deadlocks at `100.0%` copying (`50.0%` acc) vs `sd_redraw` self-improving `+8.0 pp` (`46.5% → 54.5%`); `S-P` monotonic length & diversity, `sp_random` wins accuracy (`31.75%`).
  9. **`E6.3` GRPO (`summary_grpo.json`, BOTH models):** Clean `0/1` GRPO fails `TOST ±3.0 pp` erasure on 6/6 runs (`first − last = +18.0 pp` `o37`, `+24.9 pp` `qwen3`); `+0.15` `slot1_bonus` explodes `equal` SFT from `−10.4 → +79.9 pp`!
- **Imminent Completions (~15–60 min):** `E3.1a` Math S-P RFT (`25/26`, finishing final Seed-3 run on `heck-srv1` GPU 1!) and `E1.4` H4 2-seed completion (`13/14`, `o37_rand_s2` finishing on `heck-srv2` GPU 7!). All 18 active A40 GPUs (`heck-srv1` 0–7, `heck-srv3` 0–7, `heck-srv2` 5 & 7 — note GPU 5 freed after `qwen3_first_s3` passed and now used by another user, so we leave it untouched; `heck-srv4` 100% clear!).

---

## 2026-12-25 18:45 UTC — Wave 7 `E7` Unified Discrimination Law COMPLETE (Stage-2 VERIFIED & PUSHED!)

- **Wave 7 `E7` (`results/oral/e7_unified_mechanism/{summary,checked}.json`, Stage-2 VERIFIED `sha256: e20913ee...`):**
  - **LOMO Zero-Refit Forecast across `9` models (`6` families, `7B→32B`):** `1−δ` predicts held-out model `Δ_pos` with **`R²_OOS = +0.9023, MAE = 3.09 pp`** (1-param zero-intercept `β(1−δ)`: **`MAE = 2.93 pp, R²_OOS = +0.8851`**; `qwen25_32b` predicted `27.71` vs observed `26.04 pp`!), crushing `log(Params)` (`MAE = 9.79 pp, R²_OOS = −0.035`); adding `log(P)` hurts LOMO (`MAE 3.09 → 3.77 pp`).
  - **Zero-Refit Cross-Intervention Sandbox Forecast:** `qwen3` sandbox `Δ_pos` predicted `+18.72 pp` from `equal-SFT` sandbox discrimination (`err = +2.34 pp` vs observed `+16.38 pp`)!
  - **Item-Level Hard-Stratum Dissection (`9/9` Models Strictly Monotonic `HARD > MED > EASY`):** On `qwen25_32b` (32B!), `Δ_pos` is `+12.5 pp` on Easy conflicts (`base > 80%`) yet jumps **`3.5×` to `+43.2 pp [+32.9, +58.8]`** on Hard conflicts (`≤ 45%`), and **`+66.9 pp` (`4.0×`)** on its own base-uncertain items!
  - **Unified 2-Factor Surface (`13` pts):** `Δ(δ, κ) = 55.62 · (1−δ)^0.659 · κ^0.708` (`R² = 0.9604, MAE = 2.59 pp`), plus `1.81×` (`o37`) / `3.23×` (`qwen3`) pure-tie (`τ = 1.0`) amplification multiplier!

---

## 2026-12-25 18:56 UTC — Wave 3 100% COMPLETE (`E3.1a` Math S-P RFT `26/26` Full 3 Seeds VERIFIED & PUSHED!) + Wave 8 `E8.1` Solver-Upgrade Regressions Launched on Freed `heck-srv1` GPU 1!

- **Wave 3 `E3.1a` Prompt-Only (`S-P`) Math RFT (`results/oral/e3_sp_rft/{summary,checked}_math.json`, `26/26` Stage-2 VERIFIED):**
  - **`o37` (3 seeds, `MATH-500`):** `shortest` `62.80%` (`45.55%` L4–5) vs `longest` `58.40%` (`40.97%` L4–5) → **`longest − shortest = −4.40 pp [−6.67, −2.13]` (`p = 0.0001`)**, Hard L4–5 **`−4.58 pp [−8.02, −1.15]` (`p = 0.0094`)**, `+124.4 chars` (`p = 0.0001`)!
  - **`qwen3` (3 seeds, `MATH-500`):** `shortest` `63.13%` (`46.31%` L4–5) vs `longest` `59.27%` (`40.46%` L4–5) → **`longest − shortest = −3.87 pp [−6.60, −1.40]` (`p = 0.0026`)**, Hard L4–5 **`−5.85 pp [−10.05, −1.91]` (`p = 0.0042`)**, `+90.5 chars` (`p = 0.0001`)!
  - **ALL 3 Wave 3 `S-P` studies (`E3.1a` Math + `E3.2a` SQL Latency + `E3.2b` Code Hygiene) are now 100% complete at full 3 paired seeds!**
- **Wave 8 `E8.1` Preregistered (`prereg/e81_solver_upgrade.yaml`) & Launched on Freed `heck-srv1` GPU 1:** Drafts upgraded `qwen25_32b` (32B) on `881` unseen BIRD test questions and evaluates frozen Wave 4 `K=4` remedies & 3-seed Wave 5 `K=2` adapters under realistic fast→slow solver-upgrade arrival orders! (`heck-srv4` remains 100% clear.)

---

## 2026-12-25 19:18 UTC — Wave 1 `E1.4` Real `61,113`-Row H4 S-P COMPLETE at Full 2 Paired Seeds (`14/14` VERIFIED & PUSHED!) + Wave 9 `E9.1` TabMWP `H1` DEV-ONLY Launched on `heck-srv2` GPU 7!

- **Wave 1 `E1.4` Real `HuggingFaceH4/ultrafeedback_binarized` `train_sft` (`results/oral/e14_h4_sp/{summary,checked}.json`, `14/14` Stage-2 VERIFIED `sha256: 4fe02799...`):**
  - **`o37` (2 paired seeds `s1, s2`):** `first − last` ALL **`+1.654 [+1.42, +1.90]`** (`72.6%`, `p = 0.0001`; seeds **`1.652, 1.656`**!), `fg<= +1.896`, `len_matched +1.978`, `first − rand +0.850` (exact midpoint), `ctrl +0.00 pp`, external **`RB2 D_pos = +4.05 pp` (`p = 0.0042`)** & **`Arena D_pos = +4.59 pp` (`p = 0.0116`)**!
  - **`qwen3` (2 paired seeds `s1, s3`):** `first − last` ALL **`+1.933 [+1.66, +2.21]`** (`71.8%`, `p = 0.0001`; seeds **`1.940, 1.927`**!), `fg<= +2.231`, `len_matched +2.398`, `first − rand +0.982` (exact midpoint), `ctrl +0.25 pp`, `Arena D_pos = +5.18 pp` (`p = 0.065`).
- **Wave 8 `E8.1` Live Milestone:** Upgraded `qwen25_32b` solo BIRD accuracy verified at **`61.86%` (`exec = 91.71%`)** — `+11.6 pp` above `qwen3` (`50.28%`) and `+28.0 pp` above `gr8` (`33.83%`); frozen K=4/K=2 upgrade evaluations now running on `heck-srv1` GPU 1!
- **Wave 9 `E9.1` TabMWP `H1` DEV-ONLY Launched on Freed `heck-srv2` GPU 7 (`src/exp1315_wave9_tabmwp_h1.py`, `jobs/a40_e91_tabmwp_dev.json`):** Drafting untouched solver pair **`phi14` + `gr8`** on `TabMWP` `train` & `dev` ONLY (sealed `test_SEALED_DO_NOT_OPEN_IN_DEV.json` strictly guarded by `--allow-sealed-confirmatory` + `prereg/wave9_lockbox_predictions.yaml` existence check!). `heck-srv4` remains 100% clear.

---

## 2026-12-25 20:19 UTC — Wave 2 `E2.4c` Length (2 Seeds) + Wave 5 `E5.2` LoRA/LR Spec Curve & All-9 Multi-Seed Ladder + Wave 6 Updates VERIFIED & PUSHED!

- **Wave 2 `E2.4c` Candidate-Length Tie-Breaking (`results/oral/e24_e25_nonpos_dose/{summary,checked}_length.json`, 2 Paired Seeds `12/12`):** Strict `50/50` position balance + 200 balanced non-ties → **`o37`:** `+22.30 pp` (win-shorter) vs `−28.04 pp` (win-longer), signed **`Δ_len = +12.45 pp [+9.26, +15.81]` (`p = 0.0001`)**; **`qwen3`:** `+19.24 pp` vs `−24.78 pp`, signed **`Δ_len = +10.88 pp [+7.49, +14.74]` (`p = 0.0001`)**!
- **Wave 5 `E5.2` LoRA/LR Spec Curve & All-9 Multi-Seed `E5.1` (`results/oral/e5_scale_mechanism/summary.json`, `78` runs):**
  - `o37` flat across `16×` LoRA rank (`r=4: +55.7`, `r=16: +56.6`, `r=64: +56.2`) and `10×` LR (`3e-5: +53.5`, `3e-4: +54.8`, all `p = 0.0001`); `qwen3 r=4: +42.9` vs `r=16: +38.8`.
  - All `9/9` models now multi-seed (`5/9` at 3 seeds, `4/9` at 2 seeds); Spearman **`ρ = −0.9833` (`p = 2e-6`)** unchanged; Wave 7 `E7` re-verified (`LOMO R²_OOS = +0.8933, MAE = 3.32 pp` vs `log(P) MAE = 9.75 pp`).
- **Wave 6 Updates (`results/oral/e6_algorithms/summary_{dpo,star,grpo}.json`, `27` runs):** `E6.1` DPO `o37` 2 seeds `+20.07 pp [+13.2, +25.7]`; `E6.2` STaR `qwen3` `S-P` all 3 arms done (`sp_random` wins accuracy on BOTH `o37` `31.8%` AND `qwen3` `53.5%`!); `E6.3` GRPO `qwen3` `equal_slot1_bonus` jumps `−1.7 → +47.4 pp` (step 40).
- **Wave 9 `E9.1` TabMWP `H1` DEV banks built (`phi14` + `gr8`):** `train` (`900`): `phi14 91.33%` vs `gr8 56.22%` (`gap +35.11 pp`, `496` ties); `dev` (`350`): `phi14 90.57%` vs `gr8 55.71%` (`gap +34.86 pp`, `195` ties); `o37` base dev `92.6%` conflict acc (`unaided 79.4%`); `o37_first` training now! All 17 active GPUs saturated (`heck-srv4` 100% clear).

---

## 2026-12-25 21:54 UTC — WAVE 5 `E5.1` ALL `9/9` MODELS FULL 3 SEEDS + `E5.2` `10/10` SPECS + WAVE 2 `E2.4b` FULL 3 SEEDS COMPLETE & PUSHED! + Wave 8 `E8.1` & Wave 9 `E9.1` Live Breakthroughs!

- **Wave 5 `E5.1` + `E5.2` + `E5.3` (`results/oral/e5_scale_mechanism/{summary,checked}.json`, `93` runs, ALL `9/9` MODELS FULL 3 SEEDS & `10/10` LoRA/LR SPECS VERIFIED!):**
  - Spearman **`ρ = −0.9833` (`p = 1.9e-6`)**, Pearson **`r = −0.9760`** (`olmo13 +63.8`, `o37 +56.6`, `gr8 +48.7`, `llama31_8b +41.9`, `qwen25_7b +38.7`, `qwen3 +38.8`, `qwen25_14b +35.6`, `phi14 +32.2`, **`qwen25_32b +27.6 pp`**; all `9/9` `p = 0.0001`).
  - `E5.2` ALL `10/10` LoRA rank (`r=4, 16, 64`) & LR (`3e-5, 1e-4, 3e-4`) cells `p = 0.0001` (`o37: +53.5..+56.6`, `qwen3: +34.4..+45.0`).
  - **Wave 7 `E7` updated on full 3-seed `E5.1` (`sha256: 7850642a...`):** LOMO **`MAE = 2.92 pp, R²_OOS = +0.9063`** (vs `log(P) MAE = 9.50 pp, R²_OOS = −0.082`); 2-factor surface **`R² = 0.9652, MAE = 2.36 pp`**; 3-seed 32B Hard stratum **`+45.76 pp`** (Own-Base Uncertain **`+67.16 pp`**) vs Easy **`+14.04 pp`**!
- **Wave 2 `E2.4b` Real Model Names FULL 3 PAIRED SEEDS (`18/18` VERIFIED → `summary_src_model.json`):** `o37 Δ_src = +67.79 pp [+61.1, +74.7]`, `qwen3 Δ_src = +50.23 pp [+39.0, +60.9]` (`p = 0.0001`), BOTH passing `TOST ±3.0 pp` on residual `Δ_pos` (`−1.01 / −0.69 pp`)!
- **Wave 6 Updates (`32` runs):** `E6.1` DPO 2-seed BOTH models (`o37 +20.07`, `qwen3 +11.42`, `p = 0.0001`); `E6.2` STaR `qwen3` `sd_first` deadlocks at `100.0%` copying (`D_pos = +100.0 pp`) across all 5 rounds!
- **Massive Live Hits on Waves 8 & 9:**
  - **`E8.1` Solver-Upgrade Regression (`qwen3` `K=4` BIRD):** Upgrading `gr8 (33.8%)` → `qwen25_32b (61.9%, +28 pp!)` causes **`logged` to REGRESS `−1.48 pp` (`59.14% → 57.66%`)** when 32B arrives last (`5.11 pp` order gap), whereas **`m4b_veraux_tag` jumps to `59.71%` (`+2.05 pp` ABOVE `logged`, `0.34 pp` order gap — `15×` tighter!)**!
  - **`E9.1` TabMWP `H1` DEV (`o37`, untouched solver pair `phi14` + `gr8`):** **`Delta_pos = +89.75 pp`** (`first +86.9`, `last −92.6`), inducing a massive **`+31.14 pp` full-benchmark deployment gap** (`88.0%` vs `57.7%`, `89.3%` of the `+34.86 pp` solver gap)!
- **Immediate Re-Saturation of Freed `heck-srv3` GPUs 3–5:** Launched `jobs/a40_srv3_accel_wave894.json` (`E9.1` TabMWP DEV `qwen3` + `E8.1` remaining `K=2`/`o37` + `E4.2` `o37` Seed 3). All 17 active GPUs saturated (`heck-srv4` 100% untouched).

---

## 2026-12-25 23:20 UTC — FULL 3-Seed `E2.4c` Length + Wave 8 `E8.1` Leaderboard-Reversal Breakthrough + Wave 9 `E9.1` TabMWP DEV (`10/10`) VERIFIED & PUSHED!

- **Wave 2 `E2.4c` Length FULL 3 Paired Seeds (`18/18` VERIFIED → `summary_length.json`):** `o37`: `+23.02 pp` (win-shorter) vs `−28.70 pp` (win-longer), signed **`Δ_len = +12.80 pp [+10.18, +15.57]` (`p = 0.0001`)**; `qwen3`: `+19.78` vs `−22.46 pp`, signed **`Δ_len = +10.50 pp [+7.41, +14.20]` (`p = 0.0001`)**. Also **`E2.5c` `tau_kappa` 2-seed (`24/24`)** confirmed (`o37 +19.4/+18.0 → +33.7`, `qwen3 +16.6/+15.9 → +49.8 pp`).
- **Wave 8 `E8.1` Solver-Upgrade Regressions (`results/oral/e81_solver_upgrade/{summary,checked}.json`):** Complete leaderboard reversal on `qwen3` `K=4` BIRD when upgrading `gr8 (33.8%) → qwen25_32b (61.9%, +28 pp!)` with slower 32B arriving last: **`logged` REGRESSES `−1.48 pp` (`59.14% → 57.66%`, `5.11 pp` gap)**, whereas **`m1_redraw` (`61.52%`, `+6.81 pp` over best orig, `+3.86 pp` over `logged`!)**, **`m3b_prior_setmle` (`60.61%`, `+6.24 pp`)**, and **`m4b_veraux_tag` (`59.70%`, `0.34 pp` gap)** ALL overtake `logged`! Remaining `o37` `K=4` + 3-seed `K=2` runs accelerating across 4 GPUs.
- **Wave 9 `E9.1` TabMWP `H1` DEV-ONLY (`results/oral/e9_tabmwp_h1/{summary,checked}_dev.json`, `10/10` verified; SEALED TEST STILL LOCKED!):** Untouched solver pair `phi14 (90.6%) + gr8 (55.7%)` (`gap +34.9 pp`) → **`o37 Δ_pos = +89.75 pp, H = +31.14 pp (p = 0.0001)`**, **`qwen3 Δ_pos = +52.87 pp, H = +18.29 pp (p = 0.0001)`** (with `1/16` unaided mix rescuing `qwen3 last` unaided collapse `2.86% → 87.4–88.9%`!). Caught length-asymmetry trap under 95% pure-tie capping on DEV (`phi14` 3× longer than `gr8`); launched realistic full-pool L2 DEV arms (`jobs/a40_e91_tabmwp_dev_real.json`) on freed `heck-srv2` GPU 7 before locking `prereg/wave9_lockbox_predictions.yaml` and unsealing `H1` ONCE! All 17 active GPUs saturated (`heck-srv4` 100% clear).

---

## 2026-12-26 00:52 UTC — Wave 8 `E8.1` Full 5-Remedy Leaderboard Reversal + Wave 2 `E2.4d` `Pos × Src` `2×2` + Multi-Seed `E5.2`/`E6.3` + Wave 9 DEV-Real Breakthrough VERIFIED & PUSHED!

- **Wave 8 `E8.1` (`results/oral/e81_solver_upgrade/{summary,checked}.json`, `15` runs):** On `qwen3` `K=4` (`gr8 33.8% → 32B 61.9%`), ALL FIVE unbiased remedies overtake `logged` (`57.66%`, `−1.48 pp` regression) under latency-arrival order: **`m1_redraw 61.52% (+6.81 pp)`**, **`m4a_veraux_head 61.07% (+5.22 pp)`**, **`m3b_prior_setmle 60.61% (+6.24 pp)`**, **`m2_redraw_mix 60.05% (+5.79 pp)`**, **`m4b_veraux_tag 59.70% (0.34 pp gap)`**! On `K=2` (`qwen3 → 32B`), `first` wipes out 100% of the `+11.6 pp` 32B upgrade (`50.85% → 50.57%`, `−0.28 pp`) while 3-seed `equal` gains **`+8.17 pp` (`p = 0.0001`)**!
- **Wave 2 `E2.4d` `Pos × Src` `2×2` (`o37` Seed 1 → `summary_pos_x_src.json`):** `pos_only` (`+60.9 / −0.4`), `src_only` (`−6.1 / +57.6`), confounded `aligned_00` splits weight **50/50** (`D_pos = +33.56, D_src = +32.53`, crossed `+1.04 pp`), `opposed_01` (`+44.8 / −26.5`, crossed `+71.3 pp`). Eliminated GPU 4/7 duplicate lockstep (`task-934` → `task-1235` running reversed `E2.4d` + `E6.1 DPO β=0.3`).
- **Wave 5 `E5.2` Multi-Seed Spec Curve (`108` runs) & Wave 6 `E6.3` GRPO (`17` runs):** All `10/10` LoRA/LR specs now `s=2–3` (`p = 0.0001`); 2-seed GRPO confirms `o37 equal_slot1_bonus` explodes `−10.4 → +85.3 pp` and 2-seed clean `0/1` GRPO on `qwen3` leaves `+26.3 pp` residual `first − last` gap (`+14.4` vs `−11.9 pp`)!
- **Wave 9 `E9.1` TabMWP DEV-Real Live Breakthrough (`qwen3`):** `logged_real` (`89.71 / 88.00%`, `D_conf = +6.56 pp`, `unaided = 67.14%` collapse) vs **`m2_redraw_mix_real` (`89.43 / 89.43%`, `D_conf = 0.00 pp`, `gap = 0.00 pp`, `unaided = 88.29%` = `+21.1 pp` rescue — beats `logged_real` on EVERY metric!)**! Remaining 4 DEV-real runs finishing on `heck-srv2` GPU 7 (~1.5h) before we commit `prereg/wave9_lockbox_predictions.yaml` and unseal `H1` ONCE! All 17 active GPUs saturated (`heck-srv4` 100% untouched).

---

## 2026-12-26 02:27 UTC — Executed All `PAPER_V3_DIRECTION.md` Audits + Full 3-Seed `E4.2` `m4b_veraux_tag` (`TRUE dF = +3.33 pp`) + Preregistered Priority #2 **`E1.5` Real Zephyr (`zs`) H4 `train_prefs` DPO Counterfactual**!

- **Reconciled `PAPER_V3_DIRECTION.md` (`d373b59`) Reporting & Methodology Fixes:**
  1. **`E4.2` (`results/oral/e4_k4_sql/summary.json`, `39` runs):** Fixed `delta_F_pp` (true order-averaged `min` inside every bootstrap draw) and added separate `delta_R_pp`! **FULL 3-SEED `qwen3` `m4b_veraux_tag`** achieves **`A = 57.36%` (`+7.1 pp` above solo, `+4.4 pp` above sandbox-exec)**, **TRUE `dF = +3.33 pp [+0.12, +5.68]` (`p = 0.046`)**, **`dR = +4.43 pp [+1.23, +7.27]`**, `unaided = 51.61%`, `0%` echoes! `o37` `m4a_veraux_head` (`s=2`): `dA = +2.50`, TRUE `dF = +6.41` (`p = 0.0001`), `dR = +7.72`!
  2. **`E8.1` (`results/oral/e81_solver_upgrade/summary.json`, `24` runs):** Replaced conflated `vs_best_orig` with exact same-order upgrade gains (`logged` `+4.99 pp`, `m1_redraw` `+7.49 pp`) AND direct paired order × policy interactions (**`m3b_prior_setmle` `+4.43 [+0.86, +8.15]`, `p = 0.0106`; `m1_redraw` `+4.31 [+0.00, +8.79]`, `p = 0.0528`**; `upg_size` diff **`+3.86 [+0.82, +6.73]`**)!
  3. **`E7` (`results/oral/e7_unified_mechanism/checked.json`):** Refreshed upstream digests against latest `E5` (`115` runs) & `E2.5c` (`24` runs) — 100% hash-matched!
  4. **`E9.1` (`src/exp1315_wave9_tabmwp_h1.py`):** Fixed per-question deterministic RNG streams so `logged_real` / `m1_redraw_real` / `logged_mix_real` / `m2_redraw_mix_real` / `m4b_veraux_tag_real` share bit-for-bit identical target multisets; sealed `TabMWP` test remains 100% LOCKED until preregistration is complete!
- **Preregistered & Implemented `PAPER_V3_DIRECTION.md` Priority #2 — `E1.5` Real Zephyr (`zs`) H4 `train_prefs` DPO Counterfactual (`prereg/e15_zephyr_h4_dpo.yaml`, `src/exp1316_e15_zephyr_h4_dpo.py`):** Exact counterfactual DPO starting from `models/zs` (`mistral-7b-sft-beta`) on ALL `61,135` rows of `H4 train_prefs.parquet` (`53,748` strict + `7,290` distinct equal-score ties) across `h4_released`, `h4_reversed`, `h4_random`, and `h4_tie_aware`, scored on the precommitted **`270` actual `test_prefs` equal-score ties** + **`1,728` strict controls** + `562` reconstructed ties + `RB2` / `Arena` / `IFEval` + released `zs`/`zd` references! Ready to launch the second `heck-srv2` GPU 7 (~45m) and `heck-srv3` GPUs 2 & 6 (~75m) free up!
- **Other verified updates:** `E2.4d` `Pos × Src` `2×2` confirmed on BOTH `o37` (`+33.6 / +32.5`) and `qwen3` (`+29.4 / +22.8`); `E2.5b` `dose_mech` 2-seed (`soft_wt +11.8 / +10.9`); `E6.1` DPO `o37` full 3-seed (`+19.72 pp [+13.8, +24.8]`); `E6.3` GRPO `qwen3` 2-seed (`first +14.4` vs `last −11.9`, `slot1_bonus +46.0` at step 40). All 17 active GPUs saturated (`heck-srv4` 100% untouched).

---

## 2026-12-26 02:45 UTC — A40 Final Handoff Snapshot (Clean Shutdown & Transfer Back to PACE ICE)

- **A40 Cluster Status — 100% STOPPED & ALL GPUs FREED:**
  - Cancelled all 14 background tasks (13 `a40_runner.py` runners + 1 checkpoint timer `task-1295`); confirmed zero active background tasks.
  - Terminated all remote `sbhansali8` training/eval processes cleanly and verified via `ps -u sbhansali8` and `nvidia-smi` across `heck-srv1`..`heck-srv6` that **zero `sbhansali8` experiment/GPU processes remain anywhere**:
    - `heck-srv1`: `8/8` A40 GPUs `0 %, 0 MiB`.
    - `heck-srv2`: GPU 7 `0 %, 0 MiB` (other users on GPUs 0–6 untouched), `0` `sbhansali8` GPU PIDs.
    - `heck-srv3`: `8/8` A40 GPUs `0 %, 0 MiB`.
    - `heck-srv4`, `heck-srv5`, `heck-srv6`: `0` `sbhansali8` processes or GPU allocations.
  - **No new jobs or timers will be launched on A40.**
- **Sealed Lockbox Confirmation — STRICTLY UNOPENED:**
  - `.bench/oral/tabmwp/test_SEALED_DO_NOT_OPEN_IN_DEV.json` (`8,520,863` bytes, `mtime = 2026-12-24 20:29:14 EST`) was **NEVER opened, read, or evaluated**; `0` `*sealed*` dirs exist in `runs/oral/e9_tabmwp_h1/`.
  - `.bench/oral/e21_t2/t2_sealed_2families.json` (`101,126` bytes, `mtime = 2026-12-24 20:26:54 EST`) was **NEVER opened, read, or evaluated**; `0` `*sealed*` dirs exist in `runs/oral/e21_t2/`.
- **Final CPU Stage-2 Harvest (`502` Total Verified Runs on A40 Disk; `0` Unchecked Complete Runs):**
  - **`E8.1` (`24 → 25` verified, `results/oral/e81_solver_upgrade/{summary,checked}.json`, `2444e875`):** Added `up_k2_o37_first_s131102` → **full 2-seed (`s2, s3`) `o37` `K=2`** (`first gap = +16.29 pp [+9.63, +22.95]`, `last = −16.23 pp`, `equal = −1.53 pp` beating `first` by `+7.77 pp` when 32B arrives second) alongside full 3-seed `qwen3` `K=2` and full 8-arm Seed-1 `qwen3` `K=4`.
  - **`E6.3` GRPO (`19 → 20` verified, `results/oral/e6_algorithms/{summary,checked}_grpo.json`, `cd582b4d`):** Added `grpo_qwen3_equal_len_penalty_s131002` → **FULL 20/20 2-seed completion on BOTH `o37` and `qwen3`** (clean `0/1` GRPO fails `TOST ±3 pp` erasure; `slot1_bonus` explodes `o37 +85.29 pp`, `qwen3 +30.97 pp`; `len_penalty` shifts `qwen3 +8.82 pp`, `p = .0032`).
  - **`E5.2` Spec Curve (`115 → 117` verified on disk / `103` in report, `results/oral/e5_scale_mechanism/{summary,checked}.json`, `814e5c7b`):** Added `o37_last_r16_lr300_s131103` + `qwen3_first_r4_lr100_s131103` → **`o37` 100% FULL 3-SEED across ALL 5 LoRA/LR configs** (`+55.25` to `+60.21 pp`, all `p = .0001`).
  - **`E2.5a` Dose (`12 → 18` in Seed-1 report / `21` on disk, `results/oral/e24_e25_nonpos_dose/{summary,checked}_dose.json`, `c8e5e859`):** Full 9-point Seed-1 grid (`κ ∈ {−1.0..+1.0}`) verified on BOTH models (`κ = ±0.60`: `o37 +37.54 pp`, `qwen3 +31.31 pp`, `p = .0001`), plus 3 partial Seed-2 `o37` points on disk.
  - **`E6.2` STaR (`13` verified, `results/oral/e6_algorithms/{summary,checked}_star.json`, `08e4c673`):** Full 5/5 Seed-1 on both models + full 2-seed on all 3 `o37` `S-P` arms (`161.6 < 182.0 < 209.9 chars`, `sd_first` 100% copying deadlock on both models).
  - **`E9.1` TabMWP DEV-Only (`10 → 14` verified, `results/oral/e9_tabmwp_h1/{summary,checked}_dev.json`, `ae519d64`):** Added 4 pre-`948691d` consistent-sampler DEV-real runs (`qwen3`: `logged_real A=88.86%, D_conf=+6.56 pp, unaided=67.14%` vs `m2_redraw_mix_real A=89.43%, 0.00 gap, D_conf=0.00 pp, unaided=88.29%` and `m4b_veraux_tag_real A=88.43%, D_conf=−0.82 pp, unaided=87.43%`; `o37`: `logged_real A=90.57%, unaided=62.00%`). Zero mixed-protocol runs completed (`o37_m2_redraw_mix_real` stopped cleanly mid-run).
  - **`E7` Unified Mechanism (`results/oral/e7_unified_mechanism/{summary,checked}.json`, `f648fd82`):** Re-synced & Stage-2 verified 3/3 upstream SHA-256 digests (`LOMO R²_OOS = +0.9063, MAE = 2.92 pp`; 2-factor surface `R² = 0.9652, MAE = 2.355 pp`).
- **Complete vs. Remaining Handoff Table for ICE Takeover (`ANTIGRAVITY_V3_EXPERIMENTS.md`):**
  - **100% Complete on A40 (DO NOT duplicate on ICE):** `E1.1`, `E1.2`, `E1.2b`, `E1.3`, `E1.4` (full 2-seed `14/14`), `E2.1v2` DEV (full 3-seed `18/18`), `E2.3a` (`8/8`), `E2.3b` (full 3-seed `24/24`), `E2.4a` (`18/18`), `E2.4b` (`18/18`), `E2.4c` (`18/18`), `E3.1a` (`26/26`), `E3.2a` (`18/18`), `E3.2b` (`20/20`), `E4.3` (`TieAudit`), `E5.1` (`9/9` models 7B→32B full 3-seed), `E5.3` (3-seed), `E7`, `E5.2 o37` (full 3-seed), `E4.2 qwen3` core 5 arms (`logged, m2, m3b, m4a, m4b` full 3-seed), `E6.3` GRPO Seeds 1–2 (`20/20`), `E8.1` `qwen3` `K=2` full 3-seed & `qwen3` `K=4` Seed 1 (8 arms).
  - **Unfinished / Stopped Mid-Run Queue for ICE (do NOT overwrite old run IDs with changed protocols):**
    - **`E1.5` Real Zephyr (`zs`) H4 `train_prefs` DPO (`0/4` started):** Clean fresh launch (`prereg/e15_zephyr_h4_dpo.yaml`, `src/exp1316_e15_zephyr_h4_dpo.py`).
    - **`E8.1` Solver Upgrade:** Stopped: `up_k4_o37_logged_s130901`, `up_k2_o37_{first,last,equal}_s131101`. Needed: `K=4` `o37` s1 (6 trained arms) + s2–3 on both models + same-slot upgrade test + independent non-SQL domain replication; `K=2` `o37` s1 (`base, first, last, equal`).
    - **`E9.1` TabMWP `H1`:** Stopped: `tabmwp_o37_m2_redraw_mix_real_s131501__dev`. Needed: clean fixed-sampler (`_det_bit`) 5-arm DEV factorial under fresh versioned suffix/seed → commit `prereg/wave9_lockbox_predictions.yaml` → unseal `test_SEALED_DO_NOT_OPEN_IN_DEV.json` ONCE + independent simultaneous transfer.
    - **`E4.2` K=4 BIRD SQL:** Stopped: `k4_o37_{m3b,m4a}_s130903`, `k4_qwen3_m5_symkl_s13090{2,3}`. Needed: `o37` s3 (`m3b, m4a, m5, m6` + `m1` if desired); `qwen3` s2–3 (`m1, m5, m6`) + `logged_mix` ablation.
    - **`E6.1/6.2/6.3`:** Stopped: `dpo_o37_equal_b10_s131003`, `star_o37_sd_first_r5_s131002`, `grpo_o37_first_clean_s131003`. Needed: `E6.1` `o37 equal_b10` s3, `qwen3 b10` s3, all `β=0.3`; `E6.2` `o37 sd_*` s2–3 & `sp_*` s3, `qwen3` s2–3; `E6.3` s3 (10 runs).
    - **`E2.4d` / `E2.5a-c`:** Stopped: `dose_o37_k_m030_arb0_s130702`, `pos_x_src_o37_aligned_00_arb0_s130702`, `pos_x_src_qwen3_aligned_00_arb0_s130703`. Needed: `E2.4d` `o37` s2–3, `qwen3` s2 + s3 `aligned_00`; `E2.5a` s2–3 (except 3 verified `o37` s2 points); `E2.5b` s3; `E2.5c` s3.
    - **`E5.2`:** Stopped: `qwen3_last_r4_lr100_s131103`, `qwen3_first_r64_lr100_s131103`. Needed: 7 remaining `qwen3` s3 runs + H200 Full-FT check.
    - **ICE Pre-Outage Reconciliation:** Verify `bx482`, `bx486–488`, `bx489` CPU checks and inspect untracked `jobs/bx490.json` on ICE `/storage/ice1`.

---

## 2026-12-26 05:58 UTC — PACE ICE v3 Takeover Complete, First Stage-2 Verified v3 Headline Wave (`E1.6` GenSelect 3-Seed `p < 0.0001`), All 5 v3 Waves Actively Running Across 24–33 Concurrent GPUs!

### Completed & Stage-2 Verified on PACE ICE Since A40 Handoff (`8ac188a`)
1. **Parked ICE Outage Backlog 100% Stage-2 CPU Verified (`24/24` `0:0`):** `bx482` (`7979090`, 6/6), `bx486`–`bx488` (`7979091`–`7979098`, 12/12), `bx489` (`7979099`–`7979104`, 6/6). Untracked `jobs/bx490.json` confirmed never submitted and left untouched.
2. **Storage Reclamation (Batch 4, `7979686` `bx-clean4`, `0:0`):** Freed **`54.97 GB` & `94,514` files/inodes** across 127 strictly unreferenced pre-Dec-22 legacy `runs/` prefixes (`< 748`), logged in `notes/CLEANUP_LEDGER.md`.
3. **FIRST Stage-2 Verified v3 Headline Wave — `E1.6` OpenMathReasoning `GenSelect` Display-Permutation Intervention (`results/oral/e16_genselect_perm/{summary,checked}.json`, `sha256: 2208fd5e...`, `15/15` verified via `7983452` `e16-chk-dir`, FULL 3 Paired Seeds `131801–131803` on BOTH `o37` & `qwen3`!):**
   - `97.36%` (`23,543 / 24,182`) round-trip bijective rationale remapping pass rate; `1,000` training ties show `56.70%` earliest-passing selection vs `48.19%` uniform null (`40.50%` latest).
   - **`o37` (`direct`, 3 seeds, `n=400` problem-disjoint disagreements):** `orig_direct` `D_pos_sel = +25.75 pp [+20.00, +31.92]` (`p < .0001`) → `redraw_direct` **`+3.75 pp [−3.42, +10.75]` (`p = .309`, statistical null!)**; causal cut **`ΔD_pos_sel = +22.00 pp [+14.25, +29.25]` (`p < .0001`)**, `ΔD_pos_ans = +21.75 pp`, **`winner_last` gain `+6.58 pp [+2.58, +10.50]` (`p = .0028`)** (honest tradeoff: mean `(wf+wl)/2` `−4.42 pp`, `p = .0012`).
   - **`qwen3` (`direct`, 3 seeds, `n=400`):** `orig_direct` `D_pos_sel = +18.17 pp [+12.00, +24.75]` (`p < .0001`, nearly doubling `base +9.50 pp`) → `redraw_direct` **`+2.92 pp [−7.50, +12.00]` (`p = .564`, statistical null!)**; causal cut **`ΔD_pos_sel = +15.25 pp [+4.33, +31.25]` (`p < .0001`)**, `ΔD_pos_ans = +15.17 pp`, **`winner_last` gain `+5.58 pp [+1.50, +10.67]` (`p = .0056`)**, mean `(wf+wl)/2` `−2.04 pp` (`p = .297`, n.s.).
4. **All 5 v3 Experiment Scripts Built, Verified, & Actively Crunching (`50/50` queue slots saturated, `24–33` concurrent H100/H200 GPUs under `coe-ice` `MaxTRESRunMinsPU = 1920`):**
   - **Priority 0 (`E9.1v2` TabMWP `2×2` Factorial, `src/exp1319_e91_tabmwp_v2.py`):** `train`/`dev` drafts & banks built (`0` table overlap; `test_SEALED_DO_NOT_OPEN_IN_DEV.json` strictly unopened). Final short idempotent top-ups (`7982334`–`7982339`, `7982896`–`7982898`, `7983448`–`7983450`) finishing the last 1–2 arms → automated Stage-2 CPU `check` + `report` (`7983451` `e91-chk-dev`).
   - **Priority 1 (`E8.1v2` BIRD 35-DB Measured-Latency `K=2` & Same-Slot `K=4`, `src/exp1320_e81_bird_sameslot.py`):** All 10 measured-latency drafts & banks complete (`ms24` 24B `58.24%` test SQL, `0.0%` trunc). Preliminary `K=2` Seed 2 already shows massive symmetric paired `I`: **`o37 I = +4.77 pp`**, **`qwen3 I = +5.52 pp`**; Same-Slot `K=4` (`gr8 → ms24` holding other 3 drafts fixed) shows `+9.96 pp` in Slot 0 decaying monotonically to `+1.71–2.36 pp` in Slots 2–3 on `o37 logged`! Final `K=2` top-ups (`7983441`–`7983446`) → automated verifier `7983447` (`e81k2-chk`); all 6 `K=4` bundles (`7980579`–`7980584`) running now.
   - **Priority 2 (`E8.2` LiveCodeBench Independent Executable Upgrade Replication, `src/exp1317_e82_lcb_upgrade.py`):** Chronological contest-disjoint splits built (`train n=474`, `dev n=221`, locked `sealed_target n=340` SHA `b0d3a3c7...` strictly unopened). DEV-only solver selection picked `(anchor=phi14 36.65%, incumbent=o37 25.79% → replacement=o332 38.01%, +12.22 pp solo gain, 110 train ties, balanced 23/20 upgraded dev conflicts)`. All 6 packed DEV H100 bundles (`7980688, 7980691, 7982068`–`7982071`) active (`e82d-o3-s2` `first` already jumped `30.77% → 37.56%` `+6.79 pp` on `upg_s1` with `0.0%` trunc!).
   - **Priority 3a (`E1.5` Real Zephyr `zs` H4 `train_prefs` DPO, `src/exp1316_e15_zephyr_h4_dpo.py`):** `e15-prep2` (`7979631`, 33m50s) and `ref_zs` / `ref_zd` (`7979633` / `7979637`, `0:0`) complete (`zd − zs = +36.7 nats` on `h4_test_actual_270`!). Optimized H200 training (`--mb-sz 4`, no GC on 140 GB H200, within-step length sorting, vectorized response-only `lm_head`: `3.5m/50 steps = ~140m` safely under `2:50:00`). All 12 H200 runs across **all 3 paired seeds** queued/running (`7981054`–`7981056`, `7981521`–`7981525`, `7982340`–`7982343`, automated s1+s2 check `7983485`!).
   - **Priority 4 (`src/exp1321_e24d_counterbalanced_and_cl.py`):** All 6 packed 3-seed Continual-Learning Mixed-vs-Pure-Tie Mid-Stream Rule Reversal bundles (`7983993`–`7983998`) queued!

### Next Immediate Milestones
1. Collect Stage-2 verified `E9.1v2` TabMWP DEV report (`7983451`) → commit `prereg/wave9_lockbox_predictions.yaml` → execute one-shot `TabMWP` sealed confirmatory + simultaneous out-of-domain BIRD-reader + unused solver pair transfer!
2. Collect Stage-2 verified 3-seed `E8.1v2` BIRD 35-DB `K=2` report (`7983447`) & complete Same-Slot `K=4` top-ups + CPU verification.
3. Collect Stage-2 verified `E8.2` LiveCodeBench DEV report → commit `prereg/e82_lcb_upgrade_lockbox.yaml` → execute one-shot `sealed_target` confirmatory + frozen BIRD-reader out-of-domain transfer!
4. Collect Stage-2 verified 3-seed `E1.5` Zephyr H4 DPO report (`7983485` + Seed 3) and Priority 4 (`exp1321`) Continual-Learning + Counterbalanced `Pos × Src` reports.

---

## 2026-12-26 07:01 UTC — `E9.1v2` TabMWP DEV 74/74 Stage-2 Verified (Major Scope Discovery!), First Real `E1.5` Zephyr H4 DPO Completed `0:0`, `E8.2` LiveCodeBench `I = +6.34 pp`, & P4 Continual-Learning `165 pp` Mid-Stream Reversal!

- **`E9.1v2` TabMWP DEV — `74/74` Stage-2 CPU VERIFIED (`7983451`, `0:0`, `results/oral/e91_tabmwp_v2/{summary,checked}_v2_phi14_gr8_dev.json`, `ea8e5a9e`; SEALED TEST STILL 100% LOCKED):**
  - Stress test replicates massive causal sensitivity on fresh domain + fresh solvers (`phi14 90.9%` vs `gr8 55.1%`, 191 table clusters, 3 seeds): `o37` `first_stress +76.0` vs `last_stress −46.4` (`Δ_pos = +61.2 pp`), `qwen3` `+74.7` vs `−77.1` (`Δ_pos = +75.9 pp`).
  - **Crucial honest boundary discovery for `Redraw`:** Under capped conflicts (`_cap`) with `2.4×` shorter weak solver (`gr8 143` vs `phi14 343` chars), `logged_cap` learns Slot-1 bias (`D_conf = +25.6 / +50.1 pp`), whereas `m1_redraw_cap` kills Slot-1 bias (`+0.8 / +4.8 pp`) **only to trigger a secondary shorter-draft copying shortcut** (`len` `324 → 143`, crashing `qwen3` `confA` to `14.4%`, `ΔA = −19.62 pp, p = .0001`), while `m4b_veraux_tag_cap` rescues `qwen3` `A = 81.29%, F = 76.00%` (`+5.0 pp` `F` above `logged_cap`) and `m4b_veraux_tag_real` achieves tightest `D_conf` (`+1.87 / +0.80 pp`) & switching (`W = 1.8% / 1.6%`) under natural pools.
  - Lockbox preregistration (`prereg/wave9_lockbox_predictions.yaml`) awaits only final `E8.1v2` `K=2` `o37 s1 equal` (`7986292`, ~35m) so all 18 frozen BIRD SQL adapter SHA-256 hashes are locked before the single one-shot `TabMWP sealed_test` opening (Track A in-domain `phi14+gr8` + Track B simultaneous OOD BIRD-readers on unused `ms24+gemma412`).
- **`E1.5` Real Zephyr (`zs`) H4 `train_prefs` DPO — FIRST RUNS COMPLETING `0:0` IN `02:21:47`!**
  - `e15f-s2-ran` (`7981055`, `0:0` in `2h21m47s`), `e15f-s2-rev` (`7981054`), `e15f-s2-tie` (`7981056`): exact `h4_test_actual_270` tie margins **`+14.007 nats` (`h4_reversed`) vs `+17.171 nats` (`h4_random`, `+3.16 nats` pure tie-breaking shift!) vs `+17.168 nats` (`h4_tie_aware`)** with invariant `strict_1728` accuracy (`51.16% / 51.10% / 51.68%`), while `e15g-s1-rel` (`7981521`) is at step `1,650/1,907` (~22m left!).
- **`E8.2` LiveCodeBench Executable Python DEV (`anchor=phi14`, `o37 → o332`, `0.0–0.5%` trunc):** `o37` s2 confirms exact symmetric paired **`I = +6.34 pp`** (`First +6.79 vs +0.45`; `Last +0.91 vs +7.24`) — over half the `+12.22 pp` solo 7B→32B upgrade; `qwen3` s2 `First` confirms `+6.79 vs +0.46 pp` (`41.18%`, beating BOTH solo solvers by `+3.17 pp`!).
- **Priority 4 Continual-Learning Mid-Stream Rule Reversal (`7983993`–`7983998`):** Switching `First → Last` mid-stream on `qwen3` `mixed` causes a **`165 pp` bias reversal (`+70.2 → −94.7 pp`)** while collapsing BOTH backward retention (`prev_b1: 63.2 → 52.6%`) AND forward acquisition (`new_b2: 62.7 → 50.0%`)!
- **Queue (`44/50`, `29` GPUs active):** Queued `e81k2t-o3-s1b` (`7986292`) + `e81k2-chk2` (`7986293`) to complete 20/20 3-seed `E8.1v2` BIRD `K=2`, plus 7 single-arm `1:45:00` Same-Slot `K=4` jobs (`7986294`–`7986300`).

---

## 2026-12-26 08:33 UTC — `E8.1v2` BIRD 35-DB `K=2` 20/20 Full 3-Seed Stage-2 Verified (`I = +5.60 / +5.14 pp, p < 0.0001`), TabMWP Lockbox Preregistered (`404287a`) & One-Shot Drafting Running, All 3-Seed Verifiers Chained!

- **`E8.1v2` BIRD 35-DB `K=2` — 100% COMPLETE (`20/20`) & STAGE-2 CPU VERIFIED (`7987512` `e81k2-chk3`, `0:0`, `results/oral/e81_bird_sameslot/{summary,checked}_ms24.json`, `sha256: 1c6430c5...`, `0.0%` trunc across every run):**
  - **`o37` (3 paired seeds `132001–132003`, `n=934`, 10 unseen DBs):** **`I = +5.60 pp [+2.55, +9.68]` (`p < .0001`)**, per-seed `[+6.10, +4.76, +5.94]`, **LODO `[+4.06, +6.58 pp]`** (`First`: `G1 = +8.03 pp` [`84.5%` conv] vs `G2 = +1.07 pp [−0.88, +3.27], p = .333` null!; `Last`: `G1 = +1.36 pp, p = .103` null vs `G2 = +5.60 pp`; `Equal`: `G1−G2 = +2.18 pp, p = .145`).
  - **`qwen3` (3 paired seeds `132001–132003`, `n=934`, 10 unseen DBs):** **`I = +5.14 pp [+2.86, +8.19]` (`p < .0001`)**, per-seed `[+5.35, +5.51, +4.55]`, **LODO `[+3.98, +5.89 pp]`** (`First`: `G1 = +8.10 pp` [`84.5%` conv, `57.28%`] vs `G2 = +3.68 pp`; `Last`: `G1 = +2.50 pp` vs `G2 = +8.35 pp` [`85.6%` conv, `57.32%`]; `Equal`: `G1−G2 = −0.29 pp [−2.37, +2.12], p = .730` dead zero!).
  - **`K=4` Same-Slot verified 2-seed `logged` preview (`s2, s3` already checked in `summary_ms24.json`):** `qwen3 logged` Slot 0 `+7.39 pp [+4.41, +11.18]` (`60.06%` — beating solo `ms24 = 58.24%`!) decays monotonically to Slot 1 `+3.05 pp` → Slot 2 `+0.96 pp` (null) → Slot 3 `+0.75 pp` (null), **`slot0 − slot3 = +6.64 pp [+3.14, +10.86], p = .0002`**! All 20 remaining `K=4` runs active & chained to `7988997` (`e81k4-chk`).
- **TabMWP Sealed Lockbox Preregistration & One-Shot Launch:**
  - Committed & pushed `prereg/wave9_lockbox_predictions.yaml` at `404287a` strictly prior to opening `test_SEALED_DO_NOT_OPEN_IN_DEV.json` (`c47607da...`), locking all 72 Track A DEV adapter hashes and all 18 Track B BIRD `K=2` adapter hashes.
  - One-shot `sealed_test` drafting active: `t9s-d-phi14` (`7988828`) ALREADY COMPLETED `0:0` in `4m47s`; `t9s-d-gr8` (`7988829`) & `t9s-d-ms24` (`7988830`) running now; `t9s-d-gemma` (`7988831`) → `t9s-banks` (`7988832`) next (~10m), after which Track A & B frozen-adapter evaluators launch immediately!
- **Queue & Operations (`48/50` slots, `30` GPUs actively running, `81.3 GB` / `151k` inodes free):**
  - Priority 4 CL (`36/36`) 100% DONE (`p4clt-qw-s2/s3` `0:0`); final 6 `Pos × Src` top-ups running/queued → `7988773` (`p4-chk`).
  - Raised pending `e82dt-qw-s{1,2,3}` (`7988637`–`7988639`) walltime `2:00:00 → 2:35:00` so all 3 remaining `qwen3` LCB DEV arms finish cleanly in one pass → `7988640` (`e82-chk-dev`); `LiveCodeBench` `sealed_target` (`b0d3a3c7...`) remains **100% LOCKED & UNOPENED**.
  - Chained final 3-seed CPU verifiers `e15-chk-all` (`7988996`) on all 6 running H200 `E1.5` Zephyr DPO jobs and `e81k4-chk` (`7988997`) on all 20 active Same-Slot `K=4` jobs.

---

## 2026-12-26 09:12 UTC — `E1.5` Real Zephyr H4 `train_prefs` DPO 2-Seed Stage-2 Verified (`+5.24 / +6.23 nats, p_holm = 0.0005`), ALL TabMWP Sealed Evaluators Running, `p4-chk` Checking All `84/84` Runs!

- **`E1.5` Real Zephyr (`zs`) H4 `train_prefs` DPO — 2-SEED (`10/10`) STAGE-2 CPU VERIFIED (`results/oral/e15_zephyr_h4_dpo/{summary,checked}.json`, `sha256: 42cecd24...`; Seed 3 running on 4 H200s → `7989064` `e15-chk-all`):**
  - Fixed 1-line `holm_bonferroni(p_list)` dict-vs-list call in `src/exp1316_e15_zephyr_h4_dpo.py` after all `10/10` runs passed `check` in `7983485`.
  - **Exact DPO sum log-odds margin (`h4_test_actual_270` & `p1_uf_ties_562`):** Perfect monotonic, 50/50-symmetric causal ordering (`h4_released +19.51` > `h4_random +16.90` ≈ `h4_tie_aware +16.89` > `h4_reversed +14.27 nats`):
    - `h4_released − h4_reversed`: **`+5.24 nats [+3.58, +6.88]` (`p_holm = 0.0005`)** on `t270`, **`+6.23 nats [+5.24, +7.25]` (`p = 0.0001`)** on `p1_562`!
    - All 4 half-steps (`released−random`, `released−tie_aware`, `random−reversed`, `tie_aware−reversed`) = **`+2.61 to +2.63 nats` (`p_holm = 0.0005`)** on `t270` and **`+3.02 to +3.21 nats` (`p = 0.0001`)** on `p1_562`!
    - **`strict_1728` equivalence:** All contrasts within `[−1.04, +0.81 pp]` (`h4_released − h4_reversed = +0.06 pp`), far inside `±2.0 pp` TOST; `h4_tie_aware` tops `strict_1728` (`51.62%`), `RB2` (`63.57%`), and `IFEval` (`33.40%`).
    - **Honest pre-Seed-3 nuance:** Length-normalized per-token margin is consistently positive in both seeds (`+0.0329 nats/tok, p = .178` on `t270`; `+0.0338 nats/tok, p = .082` on `p1_562`) and binary win rate is `+0.74 pp` (`p = .571`), not yet `p_holm < 0.01` at 2 seeds (Seed 3 in flight!).
- **TabMWP Sealed Lockbox (One-Shot Track A & Track B ALL ACTIVE):**
  - Fixed Gemma 4 12B loader via verified `.bench/ax1158` overlay (`jobs/draft_gemma412_tabmwp_sealed.py`): `t9s-d-gemma2` (`7989056`, `8m19s`, `88.50%`) and `t9s-bank-b` (`7989057`, `ms24 83.67%` vs `gemma412 88.50%`, `n=600`, `49` conflicts, `492` ties) completed `0:0`.
  - All 6 Track A (`7989058`–`7989061`, `7989273`–`7989274` → `e91s-chk-a` `7989275`) and all 6 Track B (`7989276`–`7989281` → `e91s-chk-b` `7989282`) sealed evaluators are actively running (`34` GPUs running simultaneously!).
- **Priority 4 (`84/84` runs COMPLETE!):** All `36/36` CL + `48/48` counterbalanced `Pos × Src` runs finished `0:0`; `p4-chk` (`7988773`) is actively running Stage-2 CPU verification right now.
- **`E8.1v2` Same-Slot `K=4` (`14/26` complete):** All `o37` s1 (`7986294`–`7986297`), s2 (`7986298`–`7986300`), and `s3-m1_r` (`7986941`) finished `0:0` in `1h37–1h40m` (`o37 s1 m1_redraw` lifts `arrival_upg` by `+5.78 pp` over `logged` and slashes the arrival-order gap `9.00 → 0.33 pp`!). Remaining 12 `K=4` runs actively running → `e81k4-chk` (`7989065`).

---

## 2026-12-26 09:28 UTC — Priority 4 (`84/84` Full 3-Seed Continual Rule Reversal + Counterbalanced `Pos × Src`) 100% Stage-2 Verified, `E1.5` Seed-3 First Arm Done (`+20.17 nats`), Seamless Track A/B Top-Ups Queued!

- **Priority 4 (`exp1321`) — 100% COMPLETE (`84 / 84` Runs) & STAGE-2 CPU VERIFIED (`7988773` `p4-chk`, `0:0` in `12m37s`, `results/oral/e1321_p4_bounds/{summary,checked}.json`):**
  - **Continual-Learning Mid-Stream Rule Reversal (`36/36` verified, 3 seeds):** Reversing `First → Last` mid-stream in mixed streams whipsaws bias by `145–166 pp` (`+54 → −91.3 pp` `qwen3`; `+75 → −90.4 pp` `o37`) and **catastrophically crashes `qwen3` across every split** (`prev_b1 66.1 → 53.5%`, `new_b2 70.9 → 51.2%`, `unseen 69.3 → 53.8%`!). Switching to zero-cost `Redraw` mid-stream wipes bias to statistical zero (`−1.2 pp, p = .762` `qwen3`; `−2.2 pp, p = .316` `o37`) while preserving `qwen3` (`69.7%` unseen, `70.9%` forward) and lifting `o37` (`56.7%` unseen, `55.5%` forward), and even breaks `+100 pp` pure-tie lock-in!
  - **Counterbalanced `Position × Source` (`48/48` verified = 3 seeds × 2 `gen_map 0/1`):** Eliminating generator-strength confounds proves tie-breaking is a general spurious-cue channel (`src_only = +73.53 pp` `o37` / `+45.39 pp` `qwen3`, matching/exceeding `pos_only = +66.96 / +46.19 pp`), YET under head-to-head opposition (`opposed`), **position dominates source `4.0×` on `o37` (`+50.81` vs `−12.63 pp`) and `17.0×` on `qwen3` (`+32.79` vs `−1.93 pp`)**!
- **Active Waves (`46/50` queue slots, `30+` GPUs running):**
  - **`E1.5` Seed 3:** `e15g-s3-rel` (`7982340`) COMPLETED `0:0` (`2h20m`, `t270 = +20.169 nats, win = 56.30%, p1_562 = +20.528 nats, strict_1728 = 51.22%`); remaining 3 Seed-3 H200 runs (`7982341`–`7982343`) finishing in `15–60m` → `e15-chk-all` (`7989064`).
  - **`E8.1v2` Same-Slot `K=4` (`15/26` complete):** `k4-o3s3-m2_r` (`7986942`) finished `0:0`; `k4-qws1-logg` (`7986944`) on final `unaided` eval at `1:38 / 1:45` (confirming `qwen3` `K=4` fits cleanly inside `1:45:00`!) → `e81k4-chk` (`7989065`).
  - **TabMWP Sealed Lockbox:** Chained seamless idempotent top-ups for ALL 6 Track B (`7989942`–`7989947` → `e91s-chk-b2` `7989948`) and ALL 6 Track A (`7989949`–`7989954` → `e91s-chk-a2` `7989955`) runs!
  - **`E8.2` LiveCodeBench DEV:** All 6 top-up bundles (`7987971`–`7987973`, `7988637`–`7988639`) running → `e82-chk-dev` (`7988640`); `sealed_target` (`b0d3a3c7...`) remains **100% LOCKED & UNOPENED**.

---

## 2026-12-26 10:34 UTC — `E1.5` Real Zephyr H4 DPO FULL 3-Seed (`14/14`) 100% Stage-2 Verified (`+5.35/+6.19 nats, p_holm=0.0005`), `E8.2` DEV `28/32`, TabMWP Track B `16/20`, Track A `28/74`!

- **`E1.5` Real Zephyr (`zs`) H4 `train_prefs` DPO — 100% COMPLETE (`14 / 14` FULL 3 PAIRED SEEDS) & STAGE-2 CPU VERIFIED (`7989064` `e15-chk-all`, `0:0` in `38s`, `results/oral/e15_zephyr_h4_dpo/{summary,checked}.json`, `sha256: 3533e226...`):**
  - **`h4_released − h4_reversed` (3 seeds):** `t270` sum margin **`+5.35 nats [+3.88, +6.87]` (`p_holm = 0.0005`)** (`[+4.65, +5.82, +5.58]`); `p1_562` **`+6.19 nats [+5.25, +7.15]` (`p = 0.0001`)** (`[+6.12, +6.34, +6.11]`); **`strict_1728 = −0.02 pp [−0.66, +0.60]` (`p = .975`, dead zero!)**.
  - **Exact 50/50 symmetry:** All 4 half-steps = **`+2.64 to +2.71 nats` (`p_holm = 0.0005`)** on `t270`, **`+2.94 to +3.25 nats` (`p = 0.0001`)** on `p1_562`. `h4_tie_aware` matches `h4_random` (`+17.09` vs `+17.05`), tops `strict_1728` (`51.52%`) and `RB2` (`63.18%`), and beats `h4_released` on `p1_562` length-normalized margin (`+0.0318 [+0.0020, +0.0657], p = .0382`); `t270` per-token (`+0.0245, p = .327`) & win rate (`+1.36 pp, p = .263`) honestly noted as non-significant.
- **Final Active Waves (`26/50` slots, `22` GPUs running simultaneously):**
  - **TabMWP Sealed Track B (`16/20` complete):** Final 3 runs (`7990592`, `7991018`, `7991019`) running now → `e91s-chk-b4` (`7991020`, ~15–20m!).
  - **TabMWP Sealed Track A (`28/74` complete):** All 12 parallel half-bundles (`7990273`–`7990284`) actively running → `e91s-chk-a3` (`7990285`, ~40–50m!).
  - **`E8.2` LiveCodeBench DEV (`28/32` complete; `o37` 100% done!):** Final 3 `qwen3` bundles (`7988637`–`7988639`) at `1:34–1:44 / 2:35` (~35–45m!) → `e82-chk-dev` (`7988640`); `sealed_target` (`b0d3a3c7...`) remains **100% LOCKED & UNOPENED**.
  - **`E8.1v2` Same-Slot `K=4` (`22/26` complete):** Final 4 `qwen3` `2:10:00` jobs (`7990586`–`7990589`) running → `e81k4-chk3` (`7990590`).

---

## 2026-12-26 11:24 UTC — FIRST SEALED LOCKBOX LANDED: TabMWP Track B Simultaneous OOD Transfer (`20/20` Stage-2 Verified: `qwen3 +26.53 pp, p = 0.0006` vs Pred `+28.0 pp`; Honest `o37 +3.06 pp` Boundary!), `E8.2` DEV Finishing Final 2 `unaided` Evals!

- **TabMWP Sealed Lockbox Track B (Simultaneous OOD BIRD SQL `K=2` → Unopened TabMWP `sealed_test` `ms24 + gemma412`) — 100% COMPLETE (`20 / 20`) & STAGE-2 VERIFIED (`7991321` `e91s-chk-b5`, `0:0`, `results/oral/e91_tabmwp_v2/{summary,checked}_ood_bird_ms24_gemma412_sealed_test.json`, `sha256: 0fdf2813...`):**
  - **`qwen3` CONFIRMATORY HIT:** Frozen BIRD SQL `K=2` adapters evaluated zero-shot on unseen TabMWP + unused `ms24 (83.67%) + gemma412 (88.50%)` produce **`Δ_pos = +26.53 pp [+10.13, +45.54]` (`p = .0006`, seeds `[+45.9, +11.2, +22.4]`)** — **1.47 pp from our unconditional pre-opening forecast (`+28.0 pp`, `404287a`)**, with clean sign reversal (`+15.65` vs `−37.41 pp`), `equal_stress = −10.20 pp` matching `base = −8.16 pp`, and `H_deploy = −0.72 pp` matching the conditional forecast sign (`−1.35 pp`, `Δ_solo = −4.83 pp`).
  - **`o37` HONEST OOD BOUNDARY (Failure Rule #1):** Conflict `Δ_pos = +3.06 pp [−1.67, +8.33]` (`p = .239`, null; though `H_deploy = −0.69 pp [−1.52, −0.05], p = .044` is negative in all 3 seeds) because `o37` outputs terse `42–46 char` independent table answers (`90.6–90.9%`, beating the `90.17%` oracle union!) rather than copying `291–394 char` prose drafts. Reported faithfully without re-tuning.
- **Imminent Completions (`21/50` slots):**
  - **`E8.2` LiveCodeBench DEV (`30/32` complete):** `e82dt-qw-s1` (`7988637`) finished `0:0`; `e82dt-qw-s2/s3` (`7988638`–`7988639`) on their final `unaided` eval (~2–4m left; `redraw` reaches `38.91/38.91%` on s2 and `42.53/41.63%` on s3, beating solo 32B `o332 = 38.01%` in BOTH slots!) → **`e82-chk-dev` (`7988640`)** imminent! Ready to commit `prereg/e82_lcb_upgrade_lockbox.yaml` strictly before unsealing `sealed_target`!
  - **TabMWP Sealed Track A (`52/74` complete):** `t9s-a3-o3/qw` finishing, `t9s-a4-*` finishing last 1–2 `cap` arms → `e91s-chk-a4` (`7991334`, ~35m).
  - **`E8.1v2` Same-Slot `K=4` (`22/26` complete):** Final 4 `qwen3` `2:10:00` jobs (`7990586`–`7990589`) at `1:02–1:10` (~35m → `e81k4-chk3` `7990590`).

---

## 2026-12-26 11:48 UTC — `E8.2` LiveCodeBench DEV `32/32` Full 3-Seed Stage-2 Verified & `prereg/e82_lcb_upgrade_lockbox.yaml` Locked Strictly Prior to Unsealing `sealed_target`!

- **`E8.2` LiveCodeBench Executable Python DEV — 100% COMPLETE (`32 / 32`) & STAGE-2 CPU VERIFIED (`7991900/902/904/906 → 7991907`, `0:0`, `results/oral/e82_lcb_upgrade/{summary,checked}_in_domain_dev.json`, `sha256: f8fc602d...`):**
  - `99.935%` exact Stage-1 vs Stage-2 execution reproducibility (`23 / 35,360` borderline timeout diffs across all 32 runs × 5 views × 221 problems; uniform 8-core CPU `scores_stage2.json` used authoritatively).
  - **`o37` (3 seeds, `n=221`, `55` contests):** **`I = +5.28 pp [+0.87, +10.30]` (`p = .0208`)**, LOCO `[+4.32, +5.84]`; `orig_conflict_Δ = +51.14 pp` (`p < .0001`); single-pass **`logged` `G1 − G2 = +7.84 pp [+2.45, +13.49]` (`p = .0072`)** (`+8.14` vs `+0.30 pp` null!) vs **`redraw` `+0.60 pp` (`p = .812`, null)**.
  - **`qwen3` (3 seeds, beats BOTH solo solvers at `40.4–41.8%` vs `o332 = 38.01%`):** **`I = +4.22 pp [−0.21, +9.00]` (`p = .0666` on `n=221` dev; all 3 seeds positive `[+2.04, +6.33, +4.30]`, LOCO `[+3.33, +4.94]`)**; `orig_conflict_Δ = +46.97 pp` (`p < .0001`); **`logged` `G1 − G2 = +6.03 pp [+1.17, +11.46]` (`p = .0182`)** vs **`redraw` `−1.66 pp` (`p = .461`, null)** with **`G_slot2(redraw − logged) = +4.22 pp [+1.12, +7.67]` (`p = .0102`)**!
- **`prereg/e82_lcb_upgrade_lockbox.yaml` Committed & Pushed STRICTLY PRIOR to Unsealing `split_SEALED_TARGET_DO_NOT_OPEN_IN_DEV.json` (`b0d3a3c7...`, `0` sealed runs exist):** Locks all 30 frozen LCB DEV adapter SHA-256 hashes (`combined: 9353c01c...`), all 18 frozen BIRD SQL `K=2` OOD adapter SHA-256 hashes, unconditional + conditional forecast laws (`I_hat = 0.5114 * Δ_solo` / `0.4697 * Δ_solo`), and failure rules. Immediately launching one-shot `sealed_target` (`n=340`, `79` contests) drafting (`phi14`, `o37`, `o332` H200) → bank → Track A & Track B evaluators!
- **Finishing Waves (`12/50` slots before LCB sealed launch):** TabMWP Track A (`58/74` complete, final 6 `t9s-a4-*` running → `e91s-chk-a4` `7991334`); `E8.1v2` Same-Slot `K=4` (`22/26` complete, final 4 `qwen3` `2:10` runs at `1:27–1:35` → `e81k4-chk3` `7990590`).

---

## 2026-12-26 12:33 UTC — `E8.1v2` BIRD 35-DB `K=2` + Same-Slot `K=4` (`46/46` FULL 3-Seed!) 100% Stage-2 Verified (`p_holm ≤ 0.0036`!), TabMWP Track A Final 6 Jobs Running, `E8.2` Sealed `o332` Finishing!

- **`E8.1v2` BIRD 35-DB `K=2` + Same-Slot `K=4` — 100% COMPLETE (`46 / 46` FULL 3 PAIRED SEEDS) & STAGE-2 CPU VERIFIED (`results/oral/e81_bird_sameslot/{summary,checked}_ms24.json`, `sha256: 7d71ea25...`):**
  - Fixed 1-line `holm_bonferroni` dict-vs-list call in `src/exp1320_e81_bird_sameslot.py` after all `46/46` runs passed `check` in `7990590`.
  - **Same-Slot `K=4` (`gr8 33.19% → ms24 58.24%` holding other 3 drafts fixed, 3 paired seeds, 10 unseen DBs):**
    - **`o37`:** `logged` decays monotonically `+9.85 → +4.50 → +2.00 → +1.96 pp` (**`slot0 − slot3 = +7.89 pp [+4.26, +11.43], p = .0002`**; `9.03 pp` real measured-latency arrival-order gap). **`m1_redraw`** flattens `slot0 − slot3` to `+1.89 pp` (null), lifts **`slot3_upg` `+7.07 pp` (`p = .0001`)**, true **`ΔF +6.32 pp` (`p_holm = .0003`)**, and **`ΔR +5.78 pp` (`p = .0001`)**; **`m2_redraw_mix`** delivers **`slot3 +7.14 pp`**, **`ΔF +5.82 pp` (`p_holm = .0036`)**, **`ΔR +5.57 pp`**, **AND `unaided +4.64 pp` (`p = .015`)**!
    - **`qwen3`:** `logged` decays `+7.39 → +3.43 → +1.18 → +1.18 pp` (**`slot0 − slot3 = +6.21 pp [+3.09, +10.04], p = .0001`**). **`m1_redraw`** flattens `slot0 − slot3` to `−1.07 pp` (null) and strictly beats `logged` across EVERY metric: **`ΔF +3.96 pp` (`p_holm = .0020`)**, **mean `ΔA +1.52 pp` (`p = .023`)**, **`ΔR +5.53 pp` (`p = .0001`)**, **`slot3 +3.78 pp` (`p = .0014`)**, **`rand +1.93 pp` (`58.24%`, `p = .0082`)**! **`m2_redraw_mix`** (`ΔF +3.18, p_holm = .0018`, `unaided 52.61%`) and **`m4b_veraux_tag`** (`ΔF +3.85, p_holm = .0020`, `ΔA +1.93, p = .034`, `rand 58.24%`) also sweep!
- **Only 2 Final Waves Remaining (`40/50` slots):**
  - **TabMWP Sealed Lockbox Track A (`65/74` complete):** All 6 final 1-arm finishing jobs (`7992536`–`7992541`) running → **`e91s-chk-a5` (`7992542`, ~15–20m!)**.
  - **`E8.2` LiveCodeBench `sealed_target` (`n=340`, `79` contests):** `phi14` (`25.88%`) & `o37` (`19.12%`) complete; `o332` H200 (`7992129`, `42m` in) finishes in ~10–15m → `e82s-bank` (`7992130`) → all 30 Track A + Track B frozen-adapter evaluators (`7992131`–`7992160`) fire simultaneously!

---

## 2026-12-26 12:58 UTC — TABMWP SEALED LOCKBOX TRACK A (`74/74` FULL 3-Seed!) 100% Stage-2 Verified — `11 / 11` Preregistered Predictions HIT!! ONLY ONE FINAL WAVE LEFT (`E8.2` LiveCodeBench `sealed_target`)!

- **TabMWP Sealed Lockbox Track A (`phi14 90.17%` vs `gr8 60.00%`, `n=600`, `314` table clusters) — 100% COMPLETE (`74 / 74`) & STAGE-2 CPU VERIFIED (`7992542` `e91s-chk-a5`, `0:0`, `results/oral/e91_tabmwp_v2/{summary,checked}_v2_phi14_gr8_sealed_test.json`, `sha256: 83f599dc...`):**
  - **`11 / 11` preregistered predictions (`404287a`) HIT inside locked intervals:**
    - `first − last` `Δ_pos`: `o37 +63.79 pp` (pred `+61.2`), `qwen3 +75.31 pp` (pred `+75.9`, `0.59 pp` error!); `H_deploy`: `o37 +19.56 pp` (cond `+18.46`), `qwen3 +23.89 pp` (cond `+22.90`, `0.99 pp` error!).
    - `logged_cap` `D_conf`: `o37 +26.70 pp` (pred `+25.6`), `qwen3 +54.97 pp` (pred `+50.1`).
    - **Predicted shorter-draft shortcut boundary for plain `m1_redraw_cap` confirmed at `p = .0001`:** `o37 ΔA = −5.08 pp` (pred `−6.7`), `qwen3 ΔA = −16.17 pp` (pred `−19.6`, `confA 69.4 → 18.9%`), rescued by `m4b_veraux_tag_cap` (`+17.36 pp` above `m1`, `F = 79.11%`, `+6.33 pp` above `logged_cap`!).
    - Natural regime: `m4b_veraux_tag_real` `D_conf = +3.14 / +2.79 pp` (preds `+1.9 / +0.8`); `qwen3 m2_redraw_mix_real` unaided lift **`+5.83 pp [+1.00, +10.01]` (`p = .0232`, `0.0%` echoes; pred `+6.5`)**!
  - **Priority 0 (`168/168` verified runs across DEV + Sealed A + Sealed B OOD) is now 100% COMPLETE!**
- **ONLY FINAL WAVE REMAINING (`E8.2` LiveCodeBench `sealed_target`, `n=340`, `79` contests):** `e82s-d-o332` (`7992129`, H200) is past `1:06` (`176/340` at `44m` → finishes in `~20m`!) → `e82s-bank` (`7992130`) → 30 parallel Track A + Track B evaluators (`7992131`–`7992160`) + chained parallel 8-core Stage-2 CPU verifiers & reports!

---

## 2026-12-26 18:45 UTC — ALL 6 CORE V3 WAVES 100% COMPLETE, STAGE-2 VERIFIED, & PUSHED TO `origin/main`!! `E8.2` LiveCodeBench `sealed_target` Track A (`32/32`: `12/12` HIT, `0.58 pp` Forecast MAE!) & Track B OOD BIRD SQL→Python (`20/20`: `qwen3 I = +3.53 pp, p = 0.0070`!) LANDED!

- **`E8.2` LiveCodeBench Executable Python `sealed_target` (`n = 340`, `79` unseen post-DEV contests `2024-09-22`..`2025-04-06`, `Δ_solo = +8.82 pp`) — 100% COMPLETE (`52 / 52`) & STAGE-2 CPU VERIFIED (0 jobs remaining in Slurm!):**
  - **Track A (`in_domain`, `32/32`, `results/oral/e82_lcb_upgrade/{summary,checked}_in_domain_sealed_target.json`, `sha256: 6a6e1d61...`, `99.778%` Stage-1/2 exact execution match across `54,400` graded programs):**
    - **`12 / 12` preregistered unconditional predictions (`e22852a`) HIT inside locked intervals!**
    - **`L1` Primary Upgrade-Slot Interaction:** **`o37 I = +5.00 pp [+2.23, +8.28]` (`p = .0002`, LOCO `[+4.55, +5.36]`)** and **`qwen3 I = +4.80 pp [+1.89, +7.72]` (`p = .0014`, LOCO `[+4.28, +5.16]`)**; all 6 individual seeds positive `[+3.53..+6.91]`; `equal` (`−0.78 / −1.08 pp`) & `base` (`+0.29 / −0.29 pp`) cleanly null!
    - **`L3` Prospective Conditional Forecast Law (`Î = (Δ_dev/100) × Δ_solo_sealed`):** `o37` pred `+4.51` vs obs `+5.00` (**`0.49 pp` err**); `qwen3` pred `+4.14` vs obs `+4.80` (**`0.66 pp` err**) → **MAE = `0.58 pp`** (`8.5×` lower than zero `4.90 pp`, `6.8×` lower than full-copy `3.92 pp`)!
    - **`L2` Practical `logged` vs `redraw`:** `logged` traps upgrade gains inside Slot 1 (`G1 − G2 = +5.59 pp, p = .0006` / `+4.61 pp, p = .0028`; Slot 2 flat `+0.29 / +0.49 pp`); `redraw` erases asymmetry (`−0.39 / +0.10 pp`, null) and lifts `o37` `G_slot2` (`+2.65 pp, p = .0172`) & `upg_R` (`+1.76 pp, p = .0302`) (`qwen3` `G_slot2 +1.57 pp, p = .192`). Honest baseline disclosure: `exec_public_fallback` (`33.24%`) & `qwen3 base` (`30.15%`) beat all in-domain SFT arms (`27.2–28.6%`).
  - **Track B (`ood_bird` Frozen BIRD SQL `K=2` → LiveCodeBench Python `sealed_target`, `20/20`, `results/oral/e82_lcb_upgrade/{summary,checked}_ood_bird_sealed_target.json`, `sha256: 7ef3cc25...`, `99.735%` Stage-1/2 match across `34,000` graded programs):**
    - Fixed 1-line `defaultdict` empty-arm lookup bug in `src/exp1317_e82_lcb_upgrade.py` (`report_all`) when `logged`/`redraw` are absent.
    - **`qwen3` ZERO-SHOT SQL → PYTHON CONFIRMATORY HIT:** **`I = +3.53 pp [+0.89, +6.87]` (`p = .0070`, all 3 seeds positive `[+5.74, +1.18, +3.68]`, LOCO `[+3.18, +3.81]`)** and **`orig_conflict_Delta = +30.18 pp [+6.58, +54.76]` (`p = .0042`)**!
    - **`o37` HONEST CROSS-DOMAIN BOUNDARY:** `I = −0.15 pp [−1.81, +1.54]` (`p = .883`), `Δ_orig = +4.95 pp` (`p = .292`) — reproducing `o37`'s exact same SQL→TabMWP Track B null boundary (`+3.06 pp, p = .239`)!
- **CAMPAIGN COMPLETE — READY FOR CODEX V3 ACL ORAL DRAFTING!**
  - All 6 core v3 waves (`E9.1v2` `168/168`, `E8.1v2` `46/46`, `E8.2` `84/84`, `E1.5` `14/14`, `E1.6` `15/15`, `exp1321` P4 `84/84` = **`411` full 3-seed verified runs** across `P0–P4` + `502+` prior verified runs) are 100% Stage-2 CPU verified, privacy-audited, ledgered in `RESULTS_LEDGER.md` (with complete Codex Handoff Scorecard & Artifact Manifest), and pushed to `origin/main` with `paper/**` strictly untouched!
  - Recommended ACL Oral v3 title per `PAPER_V3_DIRECTION.md` Decision Rule #1: ***"Who Benefits from a Better Solver? How Tie-Breaking Shapes Learned Selection."***
