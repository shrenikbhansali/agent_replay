# Study 936 · Fresh Confirmation Lock Proposal (Untouched Independent Evaluation Populations)

Date: `2026-12-22` · Status: `PROPOSAL FOR CODEX / USER APPROVAL BEFORE FREEZING`

## 1. Why a Fresh Lock Is Needed (And What Remains Strictly Sealed)
All Check-in 1 studies (`920`–`935`) respected every historical lock: `878` assessment split, Study `919` (`2,307` STE & `352` ALFWorld confirmatory reserves), and Study `265` held-out xLAM confirmation splits remain 100% unopened for new tuning/selection. Before claiming paper-ready confirmatory evidence for our new unified Check-in 1 thesis (*how experience rehearsal shapes both lexical tool-selection priors and strictly-novel multi-parameter execution*), we propose locking ONE independent confirmation protocol on **completely untouched local populations** with zero overlap with STE, `921-APIGen` (`top-32` tools of `train265`), or `935-ToolACE` (`first 320` items).

## 2. Verified Untouched Local Reserve Populations
1. **Population A — Untouched Multi-Tool `ToolACE` Reserve (`1,487` unused clean prompts with `4–8` candidate tools/query):**
   - `external/cl-data/toolace/data.json` yielded `1,807` eligible single-call multi-tool prompts (`src/toolace935.py`), of which only the first `320` (`64` archive + `256` eval) were touched in Study `935`.
   - The remaining **`1,487` prompts** (deterministically hashed & disjoint by query and key from `935` and `0%` overlap with STE or APIGen) provide a large blind evaluation reserve for **Public Lineage & Unseen-Menu Interface Sensitivity (`H1`)**.
2. **Population B — Untouched Multi-Parameter Tool-Calling Reserve (`23` Unused Non-Empty `train265` Tools + `UserToolBench` / `Glaive`):**
   - `results/skills/api/train265_tasks.json` contains **`23` completely unused non-empty tools (`719` rows; `17` tools $\ge 24$ rows)** disjoint from all `32` tools used in `921-APIGen`, `928`, and `930`, AND `0%` overlap with held-out `single265`.
   - `external/cl-data/UserToolBench/` (`10` persona files, `~12 MB`) and `external/cl-data/skills/{glaive,taskbench,mt}` provide additional completely disjoint multi-parameter tool-calling families for **Cross-Display Self-Distillation & Crossed Novel-Execution Confirmation (`H2`)**.
3. **Population C — Fresh Independent Training Seeds (`93601–93605`, 5 seeds) on a Held-Out Stronger Family:**
   - Run 5 genuinely independent adapter initializations & stream shuffles (`93601–93605`) at `OLMo-2-7B` AND `OLMo-2-13B` (already locally cached, zero download risk) or an eligible newer open 7–9B checkpoint (excluding all Qwen/DeepSeek derivatives per site policy).

## 3. Proposed Confirmatory Primary Endpoints (Holm-Bonferroni Controlled, $\alpha = 0.05$)
- **Endpoint 1 (Self-Distillation vs. Recorded Imitation on Strictly Novel Non-Empty Execution, `H2`):**
  - **Comparison:** `SD_L4` (aided-to-unaided self-distillation, `1×` verifier budget) and `SFT_U` (uniform re-pairing) vs. `SFT_T` (recorded-success imitation) on **unaided `D` strictly-novel exact-match execution** AND direct GPU crossed executor swap `V(01) − V(00)` (with fixed calibrated parent selector `S_0`), across 5 independent histories (`93601–93605`) on Population B (disjoint tools!).
  - **Pre-declared decision rule:** Confirm if (i) `V(01) − V(00) > +3.0 pp` on strictly novel non-empty payloads ($p < 0.025$), AND (ii) `SD_L4` beats `SFT_T` on unaided `D` strictly novel exact match with lower `L → D` withdrawal drop at $\le 1/4$ the verifier calls.
- **Endpoint 2 (Realistic One-Attempt Policy Reversal Prevention, `H3`):**
  - **Comparison:** `stream_U` / `SD_L4` vs. `stream_T` under realistic 1-attempt-per-request own-stream self-training (selecting under assisted `L`, deploying under unaided `D` after example withdrawal), across 5 independent balanced-start seeds (`93601–93605`).
  - **Pre-declared decision rule:** Confirm if `stream_T` incurs a larger `L → D` withdrawal drop than `stream_U`/`SD_L4` AND `stream_U`/`SD_L4` beats `stream_T` on deployed unaided `D` accuracy ($p < 0.025$).
- **Endpoint 3 (Incomplete-Archive `Parent-PMD + Paired-Graph` Repair on Blind Public Lineages, `H4`):**
  - **Comparison:** `Parent-PMD + Paired-Graph` vs. `Partial Arch-PMD` at 50% archive coverage on the untouched `1,487`-prompt `ToolACE` + unseen `23`-tool `APIGen` reserve across all public `SFT → DPO → RLVR` transitions.

## 4. Safeguards Before Unlocking `936`
1. Freeze split manifests, SHA-256 hashes, exact worker scripts, and Holm analysis script BEFORE running any `936` job.
2. Zero hyperparameter, prompt, or verifier changes after the lock commit.
3. Report all 5 seeds individually, clustered bootstrap CIs over independent histories × tool clusters, and preserve all nulls/reversals alongside positives.
