# Independent ACL Review: Learning from Verified Successes Across Shifting Interfaces

**Timestamp:** `2026-12-22 19:36 UTC` · **Status:** `COMPLETE`
**Role:** Independent skeptical ACL reviewer (read-only audit of development studies `1000`–`1067`, `CX_DIRECTION.md`, `notes/CX_RELATED.md`, and [Check-in 1](../checkin1/README.md)).

---

## Main Recommendation *(strictly under 1,500 words; excludes Citations & Technical Notes)*

### 1. Strongest Defensible Claim, Best Rejection Case, and Mechanism Gaps

**Strongest true one-sentence claim.** *When an LLM agent updates from verifier-approved calls across shifting prompt interfaces, success filtering over-selects agreeing `(interface, prior-context)` pairs, and reassigning credit among those exact verified tokens—at fixed targets, marginals, and step-level token histograms—causally shifts whether the agent copies prior conventions or follows the active interface, often without triggering syntax errors.*

**Most persuasive rejection argument (The Known-Converter Paradox).** A skeptical ACL reviewer will ask: *If your training fix already requires exact equivalence metadata—version tags plus archive IDs (`1030`, `1049`) or a programmatic re-renderer of prior role/axis conventions (`1060`, `1062`, `1067`)—why retrain instead of converting at inference?* Across your own pilots, deterministic conversion **ties or beats every neural fix**:
- SGD (`1030`, 14 fits): field translation shrinks Block's `+17.32 pp` conflict gain to `+0.10 pp [−0.80, 1.04]`. At abrupt shock (`1053`), Replay + field map beats Block (`+2.95 pp`; `+7.54 pp` OLMo 3), while cheap `Drop` + filter/retry trails Block by `1.5–2.6 pp` at lower token cost.
- MultiWOZ (`1060`, 7 models): deterministic prior conversion on `T` beats `I` by `+2.70 pp [1.70, 3.73]`.
- WMS (`1066/opening.json`, `o37`): deterministic `client_in_all` hits **`98.50%`** all-8 exactness off `Matched` weights—beating `Mixed` (`95.00%`).

Without a metadata-free intervention or a pivot to a **causal-diagnosis paper**, reviewers will reject this as solving an imposed shortcut with privileged metadata that already solves the task deterministically.

**Three distinct estimands that must not be conflated.**
1. *Verification selection* (`1000`, `1059`): Excess agreement (`+17.5 pp` SGD; `+32.7–45.5 pp` MultiWOZ) uses a forced 50/50 4-attempt grid—proving collider bias under synthetic traffic, not natural product frequencies. Single-attempt logs (`1030`, `1049`) cannot identify within-item interaction without matching separate requests sharing identical retrieved records.
2. *Fixed-support credit vs. changing support* (`1012`, `1030`, `1062`): `I`/`Uniform` add loss to previously failed cells (`365 → 705` rows in `1060`), whereas `Switch`/`Block`/`Half` fix positive row counts and token histograms. Yet `1062` is **non-monotone**: moving all eligible pairs (`Switch`) crashes Granite all-8 from `76.0%` (`Half`) to `4.0%` (`C: 77.4 → 55.1%`). The learner tracks the 50/50 credit balance, not "invariance from conflict."
3. *Closed-loop deployment* (`1049`, `1061` live): Once updates alter future approvals, `Block` vs. `Replay` confounds credit with **more data and steps** (`180 vs. 148` steps, `+147k` tokens in `1049` abrupt) and altered survival—explaining why `1061` flips sign between fixed logs (`Original − Actual = −13.22 pp` `D`, `−5.14 pp` retry `X`) and live streams (`+23.28 pp` `D`, `+0.89 pp` retry `X`). Likewise, `1035` isolates collector transmission (`+10.00 pp`) only on *mutually solved* items; with all-positive support (`1052`), transmission drops to `+0.89 pp [−0.07, 1.81]`.

**Sharpest falsifying observations already in hand.**
- *Gate backfire (`1061`, `1053`):* Crediting the original conflicting prompt (`1061`) lifts direct `X` (`+14.86 pp`) yet **degrades retry-protected `X` (`−5.14 pp`)**, translated `X` (`−9.86 pp`), and `D` (`−13.22 pp`) as legal-but-wrong calls jump `+14.7 pp`, blinding the schema gate. In `1053` abrupt shock, `Block` raises legal-but-wrong calls `+13.93 pp` (`+20.98 pp` OLMo 3).
- *Ceilings, low support, & reuse:* Mistral 24B (`1030`) gains `+0.82 pp` `X` while losing `−7.67 pp` `D` and `−8.08 pp` `X/C/D`. In `1066/opening.json` (`o37 Matched`), `X` is already `74.25%` (`11.75%` parse fails, `6.12%` silent opposite maps) with only `30/256` `1001` practice queries—leaving `1067 Half` just `15` swaps (`3.5%` of approvals) while `T` already receives `40.1%` conflicting approvals. Fit variance is wide (`1062` OLMo 2 `+53.0 → +25.5`; `1049` Granite mixed X-probe `+0.33` vs. OLMo 3 `+12.16`). Reusing 730 SGD / 200 MultiWOZ turns yields paired CIs that catch unconditional shortcuts (all-8/all-X), but condition on fixed fits and do **not** prove dataset or model-population generality.

---

### 2. Closest Prior Work (Summary)

*Full table, direct URLs, verified sections, and unverified-section flags are in Technical Note A.*

Five literatures overlap heavily: (1) **Counterfactual augmentation:** *CAD* (Kaushik et al., ICLR 2020) and *ContextLift* (Mai & Kaczér, 2026) break spurious cues via paired edits or verbatim context swaps. (2) **Group balancing & LoRA debiasing:** *Group DRO* (Sagawa et al., ICLR 2020), *Simple Data Balancing* (Idrissi et al., CLeaR 2022), and *GRASP* (Gilligan-Lee et al., 2026) rebalance groups or project out LoRA shortcuts. (3) **Selective labels & policy confounding:** *Selective Labels* (Lakkaraju et al., KDD 2017) and *Bad Habits* (Suau et al., RLC/RLJ 2024) formalize approval censoring and on-policy trajectory habits. (4) **Recovery relabeling & context distillation:** *STaR* (Zelikman et al., NeurIPS 2022), *Context Distillation* (Snell et al., 2022), *SCoRe* (Kumar et al., ICLR 2025), *SDFT* (Shenfeld et al., ICML 2026), *OPCD* (Ye et al., 2026), *AgentHER* (Ding, 2026), *HERO* (Liu et al., EMNLP 2026), and *CGSI* (Liu et al., 2026) train on recovered/assisted answers in harder or stripped contexts. (5) **Tool interface drift:** *SGD-X* (Lee et al., AAAI 2022), *PIPE* (Gu et al., ICML 2026), *CIPR* (Tajdini et al., 2026), and *SchemaShield-Lite* (Chattopadhyay et al., 2026) cover interface reliance, cross-interface KL consistency, and schema-retry repair.

**Drop priority claims on** interface reliance, schema augmentation, policy confounding, retry/hindsight relabeling, or access-vs.-execution. The **unclaimed core** is strictly: *(i) isolating verifier-selected `(interface, context)` pairing at fixed targets, marginals, and positive support (`Block`/`Half`), (ii) silent-valid-wrong gate backfire, and (iii) collector-to-learner transmission via paired log recombination (`1035`).*

---

### 3. Two Most Decisive Experiments

#### A. Low-Cost Control: Metadata-Free Pairing (`Blind-Block`) & Net-Utility Audit
- **Question:** Can a learner identify interchangeable contexts from an ordinary 1-attempt log **without** version tags, archive IDs, or a translator?
- **Design:** Reuse existing `1030`/`1049` logs (~4–6 GPU-h across OLMo 3 7B, Granite 8B, OLMo 2 13B, Mistral 24B). Strip all version tags and archive IDs. Pair two approved prompts purely from log text when they share **identical retrieved user utterances** (or identical argument values) while emitting distinct surface schemas (`Blind-Block`), then swap demonstration blocks.
- **Baselines:** (1) `Drop` training demos + schema-rejection retry at inference (zero metadata); (2) *ContextLift*-style random-donor swap (tests aligned contrast vs. generic noise); (3) Oracle-metadata `Block`.
- **Scoring & drop rule:** Score `X`, `C`, `D`, and **net utility** $U_\lambda = \text{correct} - \lambda \cdot \text{legal\_wrong}$ ($\lambda \in \{0,1,2\}$) with/without retry. Drop deployment-algorithm claims—keeping `Block`/`Half` strictly as causal probes—if `Blind-Block` fails to beat *both* `Drop + retry` ($\lambda=1$) and random-donor swap by $\ge +3$ pp on $\ge 3$ models.

#### B. External-Validity Experiment: Prose-Documented Semantic Drift + Unseen Conventions
- **Why not scale `1066/1067` WMS as-is:** `1066/opening.json` shows a 5-line header converter (`client_in_all`) gets `98.50%` (beating `Mixed` `95.00%`), while `o37 Matched` leaves only `30/256` `match_only` items.
- **Design:** Fresh split (disjoint from SGD/MultiWOZ) spanning **four** silent-error conventions (axis order, inclusive/exclusive dates, metric/imperial units, net/gross pricing) stated **only in prose tool docs** (no machine-readable `SRS`/`CRS` tags), starting from **off-the-shelf instruction models** (no `Matched` warm-start) on a 1-attempt mixed stream. Hold out **two unseen conventions** at test time (like `1066` `Alias CB`, `46.25%`) to test doc reading vs. flag memorization.
- **Trivial baseline:** One-time **LLM-extracted normalizer** per doc update (`1004`) plus `Drop + retry`.
- **Scoring & drop rule:** Score simultaneous all-pair execution on unseen conventions, silent wrong-nonempty rate, and amortized tokens. Drop training-cure claims—committing to diagnosis/evaluation—if off-the-shelf models show $<5$ pp excess agreement, OR a one-time LLM-extracted normalizer beats balanced rehearsal at lower amortized cost.

---

### 4. Paper Choice, Top Three Objections, and Cuts

**Paper choice.** Write a focused **causal-mechanism and evaluation-warning ACL paper** (*"What Verification Selects: How Learning from Approved Calls Installs Silent Interface Shortcuts"*): (1) fixed-marginal/fixed-support causal identification (`1000/1012/1030`, `1059/1060/1062`, 7 models to 32B); (2) silent legal-but-wrong failure, gate backfire, non-monotone dose collapse, and collector transmission (`1035`, `1053`, `1061`, `1062`); and (3) honest limits (`1018`, converter dominance in `1053`/`1060`/`1066`, `1064`, plus Experiment 1). Pitch a training cure *only* if Experiment 1 or 2 beats conversion.

**Three senior-reviewer objections (by severity):**
1. **Converter dominance (Fatal if pitched as a remedy):** Every intervention assumes metadata/converters that already beat retraining at inference (`1053`, `1060`, `1066`).
2. **Contrived warm-start, synthetic traffic, & dev reuse (Major):** `Matched` warm-starts impose the shortcut (`1059` `Parent` already fails at `2.25% X`), traffic is 50/50 synthetic, 7–14 fits reuse 730 SGD / 200 MultiWOZ turns with fit-conditioned CIs, and `1066` `o37` hits low support (`30/256` `1001`).
3. **Crowded 2025–2026 prior art (Major):** Without narrowing to fixed-marginal/fixed-support verification selection and silent legal errors, reviewers will subsume the paper under `PIPE`, `CIPR`, `ContextLift`, `Bad Habits`, `SDFT`/`OPCD`, and `Idrissi (2022)`.

**Impressive-looking experiments to OMIT:**
- **`1051` forecasting:** `8.54 pp` MAE, wrong signs on `D` (`2/7`), `C` (`3/7`), vs-retry (`2/7`); ties constant "always swap" on regret.
- **`1055` synthetic 3-way parity:** `+95.55 pp` collapses to `3.06%` on rewording + reorder; `1056` confirms real approvals rarely populate the cells.
- **Raw `1049` Abrupt W5 `+58.36 pp` headline:** Overstates gain over `Drop + filter` (`+2.62 pp`) and hides the `−2.95 pp` field-map reversal (`1053`).
- **Unmodified `1067` WMS `Half − T`:** `30/256` support (`o37`) and `98.50%` converter ceiling weaken `1062` unless re-scoped per Experiment 2.
- **Legacy STE `833–919` Arch-PMD:** Keep strictly as a separate paper.

---

## Technical Notes & Verified Citations *(Excluded from 1,500-word limit)*

### Technical Note A: Closest Prior Work Verification Table

*All public searches used topic/title keywords only; no local data, scores, paths, or unpublished text were sent externally. Where exact PDF section numbers could not be directly verified from primary full text in search indices, they are explicitly marked **`[unverified section numbers]`**.*

| Area | Citation (Year, Venue & Status) | Direct URL | Verified Sections / Scope | What Is Shared | What Differs Here | Statements to Drop |
|---|---|---|---|---|---|---|
| **Counterfactual Augmentation** | Kaushik, Hovy & Lipton (2020, **ICLR 2020**, published) — *Learning the Difference that Makes a Difference with Counterfactually-Augmented Data* | https://openreview.net/forum?id=Sklgs0NFvr (arXiv: https://arxiv.org/abs/1909.12434) | §§3–5 (human counterfactual collection, OOD tests, representation analysis) | Breaking spurious context–label correlations via minimal paired edits | Here *targets are fixed* (same verified tokens) and only *existing* prompt contexts are swapped at fixed marginals, with no human editing | Any claim that paired counterfactual training breaks shortcuts for the first time |
| **Counterfactual Context Swap** | Mai & Kaczér (2026, **arXiv preprint**) — *ContextLift: Breaking the Spurious Correlation Behind Conditional Emergent Misalignment* | https://arxiv.org/abs/2610.21633 | §2 (*Setting, Conditional EM as a spurious correlation, ContextLift*) | Transplanting verbatim context strings across fine-tuning rows to break spurious context conditioning | ContextLift duplicates rows with random unrelated context (changing support/relevance); `Block`/`Half` swap *semantically equivalent* contexts at fixed support & token histograms | Claiming verbatim context transplantation across prompts is novel without random-donor control |
| **Group Balancing** | Sagawa et al. (2020, **ICLR 2020**, published) — *Group DRO*; Idrissi et al. (2022, **CLeaR / PMLR**, published) — *Simple data balancing achieves competitive worst-group-accuracy* | https://arxiv.org/abs/1911.08731 · https://arxiv.org/abs/2110.14503 | Idrissi §§2, 4–5 (class/group imbalance, subsampling/reweighting `SUBG`/`RWG`) | Reweighting/balancing majority vs. minority spurious-correlation groups fixes worst-group failure | Here majority/minority imbalance is *endogenously created by an agent's own verifier*, and `Half`/`Block` operate *within* fixed group marginals & fixed positive row counts | Claiming group reweighting or `Uniform` balancing is a novel algorithmic idea |
| **Unsupervised LoRA Shortcut Removal** | Gilligan-Lee et al. (2026, **arXiv preprint**) — *GRASP: Unsupervised Identification and Removal of Spurious Correlations During Fine-Tuning* | https://arxiv.org/abs/2605.27676 | §§2, 4 (causal account of curation-induced spurious factors, gradient projection on LoRA) | Curation/selection induces spurious correlations in LoRA fine-tuning | GRASP projects LoRA gradients unsupervisedly without context metadata; here causal credit is reassigned via explicit paired displays | Claiming LoRA fine-tuning spurious-correlation diagnosis is unstudied |
| **Selective Labels** | Lakkaraju et al. (2017, **KDD 2017**, published) — *The Selective Labels Problem* | https://dl.acm.org/doi/10.1145/3097983.3098066 `[unverified section numbers]` | Selective observation of outcomes under prior decision policies; contraction evaluation | Approval/selection censors counterfactual outcomes and biases downstream evaluation | Applies selective-label censoring to *self-training LLM agents*, showing verifier approval induces joint `(interface, context)` collider bias | Treating "filtering by success biases training data" as a newly discovered statistical phenomenon |
| **Policy Confounding** | Suau, Spaan & Oliehoek (2024, **RLC / RLJ 2024**, published) — *Bad Habits: Policy Confounding and Out-of-Trajectory Generalization in RL* | https://arxiv.org/abs/2306.02419 `[unverified section numbers]` | Formalization of policy-induced trajectory narrowing & spurious observation–reward habits | Self-generated on-policy trajectories create spurious correlations that fail under shift | Studies *supervised verified-call replay* across discrete tool interfaces with exact fixed-marginal counterfactual interventions (`1012`, `1035`, `1062`) | Claiming priority on policy-induced confounding or self-reinforcing "bad habits" |
| **Recovery Relabeling & Context Distillation** | Zelikman et al. (2022, **NeurIPS 2022**, published) — *STaR*; Snell et al. (2022, **arXiv**) — *Context Distillation*; Kumar et al. (2025, **ICLR 2025**, published) — *SCoRe* | https://arxiv.org/abs/2203.14465 · https://arxiv.org/abs/2209.15189 · https://arxiv.org/abs/2409.12917 `[unverified section numbers]` | STaR rationalization (hinted recovery trained on unhinted prompt); Context Distillation; SCoRe multi-turn self-correction | Training on answers recovered under easier/hinted prompts while conditioning on the harder original prompt (`1061`) | `1061` reveals a *negative tradeoff* (crediting `Original` raises direct `X` yet *degrades* retry-protected accuracy by `−5.14 pp` via legal-wrong inflation) | Claiming novelty for relabeling recovered/assisted answers into original prompts |
| **Agent Hindsight & Self-Distillation (2026)** | Shenfeld et al. (2026, **ICML 2026**, published/spotlight) — *SDFT*; Ye et al. (2026, **arXiv**) — *OPCD*; Ding (2026, **arXiv**) — *AgentHER*; Liu et al. (2026, **EMNLP 2026 Findings**) — *HERO*; Liu et al. (2026, **arXiv**) — *CGSI* | https://arxiv.org/abs/2601.19897 · https://arxiv.org/abs/2602.12275 · https://arxiv.org/abs/2603.21357 · https://arxiv.org/abs/2606.11559 · https://arxiv.org/abs/2611.30075 `[unverified section numbers]` | On-policy demonstration/context distillation, hindsight relabeling of failed trajectories, context misalignment (`CoMi`) | Distilling assisted/recovered agent behavior into unassisted weights; diagnosing context-removal failures | Distinct only in *fixed-token / fixed-marginal causal credit assignment* and *same-target silent legal-error* analysis under schema shifts | Claiming priority on self-distillation, retry relabeling, or skill-internalization misalignment |
| **Tool Interface Drift & Repair** | Lee et al. (2022, **AAAI 2022**, published) — *SGD-X*; Gu et al. (2026, **ICML 2026 / PMLR v306**, published) — *PIPE*; Tajdini et al. (2026, **arXiv**) — *CIPR*; Chattopadhyay et al. (2026, **arXiv**) — *SchemaShield-Lite* | https://arxiv.org/abs/2110.06800 · https://proceedings.mlr.press/v306/gu26g.html · https://arxiv.org/abs/2610.20576 · https://arxiv.org/abs/2610.23342 | PIPE §§3–4 (protocol perturbation); CIPR §§3.1–3.3 (canonicalization, paired interface KL); SchemaShield-Lite (validation + retry repair) | Trajectory-SFT binds agents to tool interfaces; schema augmentation, KL invariance, and schema-retry repair recover losses | Isolates *verification-selected pairing* at fixed individual-interface exposure AND documents *schema-valid silent opposite execution* (`1059–1062`, `1066`) that `SchemaShield-Lite` cannot detect | Claiming priority on tool-interface reliance, SGD-X schema robustness, or schema-validation retry |

---

### Technical Note B: Audit of Specific Quantitative Red Flags Across Studies `1000`–`1067`

1. **WMS `1066/opening.json` (`o37_106601`) Pre-Intervention Support & Ceiling Check (Crucial for `1067`):**
   - `Matched` practice approvals (`exact`, 256 Single questions × 4 cells): `853/1024`, `by_cell = [256, 161, 181, 255]`, recorded conflict share = `40.09%` (`342/853`) vs. independent `52.13%` (excess `+12.04 pp`).
   - Pattern breakdown: `1111` (all 4 pass) = `116`, `1011` = `65`, `1101` = `44`, `1100` = `1`, **`1001` (`match_only`) = only `30`** (`25` under `weak`, `6` under `valid`!). Thus `1067 Half` swaps only **`15` questions (`30` rows / `853` = `3.5%` mass)**, shifting conflict share only `40.1% → 43.6%`.
   - `Matched` Dual evaluation: `pixel_X = 74.25%` (`AB = 58.25%`, `BA = 90.25%`), `parse_fail_X = 11.75%`, `valid_X = 88.25%`, `copy_X = other_pixel_X = 6.12%`, `pixel_all = 30.50%`, `pixel_all16 = 17.50%`. Meanwhile, **deterministic `client_in_all` / `client_out_all` achieves `98.50%` all-8 (`99.62%` `X`)** right on `Matched` weights—exceeding `Mixed` (`95.00%` all-8, `97.75%` `X`).
   - `Alias` (`C = WMS 1.3.0 CRS:84`) asymmetry: `Matched` hits `AC = 100.0%`, `CA = 99.75%`, `BC = 90.0%`, **`CB = 46.25%`** (vs. `Mixed CB = 98.25%`). This unseen-profile transfer (`CB`) is the sharpest signal in `1066`, NOT `Matched` silent-opposite maps (`6.12%`).
2. **MultiWOZ `1059`–`1062` Non-Monotone Collapse & Warm-Start Caveat:**
   - `1059` `Parent` (before `Matched` training) already scores `54.25% C` vs. `2.25% X` (`63.31%` reversed), so `Matched` (`81.90%` opposite) amplifies an existing shortcut rather than proving spontaneous emergence from a neutral learner.
   - `1062` nested curve shows sharp non-monotonicity: `0 → 16 → 1/2 (Half) → All eligible (Switch)` yields Granite all-8 of `0% → 76.5% → 76.0% → 4.0%` (`C` collapses `77.38 → 55.06%`), while individual `X` stays flat (`75.6 → 76.4%`).
   - `1060` 7-model converter comparator (`T` with prior re-encoded) leads `I` by `+2.70 pp [1.70, 3.73]` on complete states.
3. **SGD `1030` / `1049` / `1053` / `1061` Practical Dominance & Backfire Check:**
   - `1030` 14-fit `Block − Replay`: `+17.32 pp` direct `X`, drops to `+3.89 pp` vs. Replay+retry, **`+0.10 pp [−0.80, 1.04]`** with translation; Mistral 24B regresses on `D` (`−7.67 pp`) and `X/C/D` (`−8.08 pp`).
   - `1053` abrupt shock (OLMo 3 + Granite): `Block` beats `Replay + filter` (`+10.66 pp`) and `Replay + retry` (`+8.36 pp`), yet trails `Replay + field map` (`−2.95 pp`, `−7.54 pp` OLMo 3), beats `Drop + retry` by only `+1.64 pp [−1.36, 4.72]`, and inflates legal-but-wrong calls by `+13.93 pp [10.00, 18.28]`.
   - `1061` fixed vs. live sign reversal: Fixed `Original − Actual` gives `+14.86 pp` direct `X` but `−5.14 pp` after retry, `−9.86 pp` after translation, `−13.22 pp` on `D`; live stream gives `+24.37 pp` first-attempt, `+2.10 pp [−1.10, 5.15]` final correct, and `+23.28 pp` on `D`, demonstrating that closed-loop sample-count/path shifts dominate the fixed credit-assignment contrast.
4. **Negative Boundary Studies Worth Retaining Prominently:** `1018` (natural TicketTalk edits: `Cross − Original = −5.41 pp` due to `−9.23 pp` silent-constraint loss) and `1064` (3-variable interaction: `0.00%` all-16 for `T/Half/Switch/Free`, only `3–4` eligible margin-preserving requests).
