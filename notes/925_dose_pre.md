# 925b · Continuous Exposure Dose Curve, Mid-Dose Reversal, and Prospective 1B-to-7B Forecast

22 December 2026 · Development protocol · [Synthesis](../CHECKIN1_SYNTHESIS.md) · [Worker](../src/dose925.py)

## Scientific Question
Under matched-batch four-display continual replay on STE (holding introductions, total supervision, and per-batch display counts `4/4/4/4` fixed), does replay-induced display reliance scale monotonically with continuous pairing strength $r \in \{0.00, 0.25, 0.50, 0.75, 0.90, 1.00\}$ according to the theoretical log-odds curve $2\,\mathrm{atanh}(r)$, does reversing pairing orientation in the final release (`rev_0.75`) reverse the learned prior, and can a single empirical slope fitted on 1B prospectively forecast 7B dose responses and guide 20% targeted balanced replay (`933`)?

## Design
- **Nested matched-batch schedules:** Reuses exact `couple833` cached tokenizations, release boundaries, and 264 AdamW steps (`olmo1` and `olmo7`, rank-8 LoRA). For each earlier-tool pair `(left, right)` at occurrence `occ`, assign orientation $+s$ with probability $(1+r)/2$ and $-s$ with probability $(1-r)/2$ using a nested deterministic uniform draw $u \in [0, 1)$ shared across all doses $r$, giving `(left, right)` opposite signs `(s, -s)` so every batch strictly preserves `4/4/4/4` (`D/F/R/L`) counts.
- **Arms & controls:** Complementary orientations `X1` and `Y1` at each dose $r \in \{0.00, 0.25, 0.50, 0.75, 0.90, 1.00\}$ (note $r=0.00$ is the exact matched zero-dose negative control!), plus mid-dose reversal `rev_0.75` ($+0.75$ in stages 1–2, $-0.75$ in stage 3) vs. matched `hold_0.75`, across independent adapter seeds (`92501`, `92502`).
- **Dual measurement & verification:** Final checkpoint scores BOTH exact 50-way trie log-probabilities on all 3,200 dev + 400 archive prompts AND unconstrained greedy exact calls (`grade712`), sealed with realized per-tool exposures `(n_DL, n_FR, r_realized)` and independently verified on CPU.
