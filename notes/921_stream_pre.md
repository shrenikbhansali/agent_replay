# 921 & 922 · Multi-Seed Learning from Success, One-Attempt Streams, and Direct GPU Crossed Selector/Executor

22 December 2026 · Development protocol · [Synthesis](../CHECKIN1_SYNTHESIS.md) · [Parents](921_parents_pre.md) · [Worker](../src/stream921.py)

## Scientific Questions
1. **Does ordinary self-training from a genuinely balanced parent (`B`, 3 independent seeds `92101–92103`) create, preserve, or attenuate display reliance?**
2. **In a realistic one-attempt stream (only ONE random display observed per practice request, where `I == T`), which deployable update rule wins under example withdrawal (`Both → List` and `Both → Neither`): `Frozen`, `Stream-T` (as recorded), `Stream-Fresh` (re-rendered legal display), or `Stream-U` (uniform 4-display credit)?**
3. **Under direct GPU crossed selector/executor evaluation $V(i,j)$ (routing actual canonical prefixes from checkpoint $i$ into checkpoint $j$ with zero shortcut approximations), how do selection vs. execution gains decompose across `empty {}`, `seen_nonempty`, and `strict_novel` calls across 3 independent seeds?**

## Design (Resolves Verified `parent921` Checkpoints Only)
- **Parents:** Independently verified `parent921.checkpoint(model, seed, arm)` for `olmo1` and `olmo7`, seeds `92101`, `92102`, `92103`, balanced `B` and biased persistence controls `X1`, `Y1`.
- **Protected evaluation hygiene:** Uses the `368` Wave-1 and `368` Wave-2 practice requests (strictly disjoint from the `834` teaching data, the `800` STE development panel, `878 end`, and Study `919` reserves) with seed-dependent independent practice shuffling. Evaluates on the **800-request STE development panel** (all 50 tools × 16 queries; zero overlap with `878 end` or `919` reserves!).
- **Two branches per `(model, seed, arm)`:**
  1. **Factorial Common-History Clones (`factorial`):** Collect all 4 displays (`D/F/R/L`) on Wave-1 practice; compute pre-update forecast signs $d_i=(DL-FR)/n$ from practice alone; clone the exact same parent on the exact same accepted targets under **`T`**, **`I`**, **`C`**, **`U`**, and **`T_rep`** (repeat `T` with fresh shuffle for optimizer noise floor), PLUS run Wave 2 for **`T2`** and **`U2`**. Score 50-way trie log-probabilities (`raw` + `Arch-PMD`), free greedy exact calls, AND **direct GPU crossed prefix-conditioned execution** for `(0, T2)` and `(0, U2)` across all 4 cells `(00, 10, 01, 11)`!
  2. **Realistic One-Attempt Own-Stream (`one_attempt`):** Draw ONE random independent display per Wave-1 and Wave-2 practice request (recording propensities, failures, zero-success tools, and token bills). Compare deployable policies **`Frozen`**, **`Stream-T`**, **`Stream-Fresh`**, and **`Stream-U`** (2 waves each, each following its own Wave-2 on-policy stream!) on the `800` dev panel across all 4 displays (measuring `L → F` and `L → D` deployment shifts and calibrated vs. uncalibrated utility).
- **Independent CPU Verification:** Separate CPU job verifies all SHA-256 hashes, strict exact-call grading (`grade712`), pre-update forecast signs, aligned `T-I` / `T-C`, deployment shift regrets, and stratified `empty {}` / `seen_nonempty` / `strict_novel` crossed decompositions.
