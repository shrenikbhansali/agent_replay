# 921-APIGen & 922-APIGen · 100%-Non-Empty Multi-Parameter Self-Training and Crossed Selector/Executor Decomposition

22 December 2026 · Development protocol · [Synthesis](../CHECKIN1_SYNTHESIS.md) · [Study 920 Findings](920_pre.md) · [Worker](../src/apigen921.py)

## Motivation (Direct Follow-Up to Study 920 Finding)
Study `920` revealed that on STE (`878`), **83% of `U2`'s calibrated `+4.69 pp` executor-swap gain at 7B** came from 0-argument empty `{}` calls (`+10.41 pp`, `n=173`), whereas non-empty seen calls gained only `+1.01 pp [-2.67, +4.87]` (`n=230`) and strict novel calls gained `+2.19 pp [-5.00, +8.77]` (`n=57`). To decisively test whether verified self-training produces genuine **non-empty argument execution acquisition** versus **tool-selection / accessibility recovery**—and whether ordinary self-training from a balanced vs. biased parent induces or preserves display reliance—we build a clean, 100%-non-empty continual stream on the audited APIGen/xLAM development partition (`train265_tasks.json`, zero overlap with Study `265` held-out confirmation or STE `6,672`).

## Stream & Splits
- **32 clean single-call tools** (top 32 tools in `train265_tasks.json`, all with $\ge 40$ unique queries and 100% non-empty typed arguments), introduced in **4 continual releases of 8 tools each**.
- **Per tool (40 unique requests/tool = 1,280 total):**
  - `8` continual teaching requests (2 archived/tool $\implies$ 64-record balanced archive)
  - `12` Wave-1 on-policy self-training practice requests (`384` total)
  - `12` Wave-2 on-policy self-training practice requests (`384` total)
  - `8` held-out development evaluation requests (`256` total, 100% non-empty typed JSON payloads, stratified by exact payload novelty vs. teaching + practice)
- **Four matched displays:** `D` (neither aid), `F` (tool list only), `R` (2 lexically nearest archive demonstrations only), `L` (both).

## Interventions & Measurements
1. **Parents (`B` balanced vs. `X1/Y1` paired) across 3 independent seeds (`92101–92103`):** Matched-batch 4/4/4/4 continual LoRA fits over 4 releases.
2. **Cloned Factorial Self-Training (`T`, `I`, `C`, `U`) + Two-Wave Trajectories (`T2`, `U2`) + One-Attempt Stream (`S_raw`, `S_fresh`, `S_unif`):**
   - Measure pre-update movable credit, aligned `T - I` on balanced starts, and deployable policy value under example withdrawal (`L → F` and `L → D`).
3. **Direct GPU Crossed Selector/Executor Matrix $V(00), V(10), V(01), V(11)$:**
   - Score exact 32-way trie log-probabilities (raw prefix and `Arch-PMD` calibrated) AND run **actual GPU prefix-conditioned greedy JSON argument generation** for both parent (`0`) and self-trained (`T2`, `U2`) executors on EVERY selected prefix—eliminating any shortcut approximation and stratifying strictly by non-empty novel vs. seen payloads!
