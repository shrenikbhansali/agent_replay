# Editorial recommendation on "Which Reward Model Wins at 32?" (version 6)

**Decision: major revision. Reframe the paper as an identification paper; do not resubmit version 6 as written.**

The mathematics is the asset. I spot-checked the following against the supplied verifiers and receipts, and found them internally consistent:
- the 29–31 extrapolations (centers 48.14/47.45; 1797/3100 pp certified);
- the completion totals (250.5/239 and 241.5/253; lead 23/1024);
- the residual identities.

The paper currently runs about eight threads, though: rematching, completions, identification, recovery, design, census, held-out choice, call caps, WMT and published audits. Several prespecified practical tests came out null. A skeptical reviewer will read the result as "a clever worst case that never changed a real decision." The fix is to claim what the evidence supports, and claim it sharply.

## 1. The discovery, the limiter, and what the evidence supports

**The finding worth remembering.** Pooled pairwise accuracy, even exhaustive and balanced over every matching, is information-theoretically best-of-two. Theorem 1 says the identifiable averages are exactly a·C(y) + b([y]). Among best-of-K accuracies, only F₁ and F₂ survive. The circle picture explains why: pair totals recover gaps between passes modulo N, but not where to cut the circle.

The GPQA realization makes this concrete on a public panel. The completions match every displayed pair score and F₁…F₁₆ at two decimals, yet give opposite winners at 32. The paired inverse makes it memorable: three later columns certify the winner on the archived answers.

**What most limits excitement.** The paper's own evidence says the worst case almost never binds in practice:
- the pair leader wins at 32 on all five PPE tasks;
- random rematching overtakes about 1.4×10⁻⁶ of the time;
- no reversal clears a prompt-bootstrap band;
- interpolation chose correctly on every masked panel;
- the WMT replication and the earlier call-cap trial failed;
- reporting radii exceed prompt bands in only 8/120 profiles.

The masked tests also ran only on panels where the leader at two stayed optimal throughout ("easy choices"). They therefore could not show the tool doing anything. A decision paper built on this record is a paper built on nulls.

**Strongest treatment with evidence in hand:**
- the exact identification theorem with full proof;
- an exact optimal-recovery theory for short tables, with sharp decision loss and certified optimal grids;
- a fully verifiable real-data realization;
- two audits of printed tables;
- an honest census showing that the worst case is rare and that sampling noise usually dominates.

That is a coherent, falsifiable contribution: what reports *can* certify, and how much that matters empirically.

**What genuinely needs more evidence:**
1. Whether reporting uncertainty ever binds for **winner gaps**, as opposed to individual accuracies, relative to paired sampling uncertainty. Section 6.1 explicitly leaves this open.
2. Whether the completions resemble anything a real model update produces. Each changed score moves from one extreme of a row to the other.
3. Any population-level benefit of certify-or-abstain over interpolation.

## 2. What would change my mind, and which paper to write

**Choose the theory/identification paper.** Its significance does not depend on improved selection, and the in-hand evidence supports it rather than undermining it.

The practical decision paper would need at least one prespecified case where certify-or-abstain beats interpolation or the leader at two on new prompts. The supplied record contains none. The alphabetical fallback on WMT even lost 7.79 pp where keeping the two-leader lost nothing.

**What would move me, for the theory paper:**
- **Novelty.** If Singh & Singh (2026, "What Fixed-Rollout pass@k Evaluations Can Identify") or Dorner et al. (2026) already contain the "only F₁, F₂" characterization or the rotation invariant, the contribution shrinks to the GPQA realization. The current one-sentence related-work treatment invites exactly this objection. Delineate precisely: pooled balanced matchings with known identities, nonlinear f, and the exact "if and only if."
- **Relevance.** Here is a realistic result that would falsify the narrative: across the existing panels, the reporting radius of each *gap* from a powers-of-two table sits below the paired cluster-bootstrap half-width of the same gap in essentially every judge-pair × budget cell. The theorems would survive, but the reporting standard would reduce to "print the column you need; worry about prompts."

  Note which way the current comparison is biased. The difference-profile radius is at most B_A + B_B ≤ 2B. Positively correlated judges have paired gap bands well below individual bands (σ√(2(1−ρ)) < σ when ρ > ½). So the 8/120 figure probably *understates* how often reporting binds for decisions. This is a conjecture, and it should be stated as one.
- **Already-falsified rescue.** "Natural shape assumptions remove the ambiguity" is answered in hand. Only 16/120 profiles are monotone, and even those leave a 9.25 pp median half-range at full budget. Promote this; it pre-empts the most common objection. One caveat: sample non-monotonicity may partly reflect finite rows rather than population shape.

## 3. Insights derivable now

### A. An exact Newton series for best-of-K, which subsumes Section 4.1 (proof checked)

Let j = T − K be the number of excluded slots, and let Δₙ = x_{n+1} − x_n (with x defined by tie averaging, as in Eq. 1). The top retained rank R satisfies

Pr(R ≥ r) = Pr(ranks 1..r−1 all excluded) = C(j, r−1) / C(T, r−1).

Abel summation then gives

**F_{T−j} = x₁ + Σ_{n≥1} Δₙ · C(j,n) / C(T,n).**

Check at T = 32, j = 2: x₁ + (x₂−x₁)/16 + (x₃−x₂)/496 = (465x₁ + 30x₂ + x₃)/496, which matches Eq. 1.

Since the m-th forward difference of C(j,n) at j = 0 is 1 if n = m and 0 otherwise, the m-column endpoint extrapolation

F̂ = Σ_{s=1}^{m} (−1)^{s+1} C(m,s) F_{T−s}

has the exact remainder F_T − F̂ = (−1)^m Δ_m / C(T,m). For m = 2 and m = 3 this reproduces the paper's two displays, including signs.

**Corollary.** With half-ulp error e, the worst-case error is E_m = 1/C(T,m) + (2^m − 1)e, and a winner is certified when the estimated gap exceeds 2E_m. With e = 0.005 pp:

| Pool size | E₂ (pp) | E₃ (pp) | E₄ (pp) | Best m |
|---|---|---|---|---|
| T = 32 | 0.217 | 0.055 | 0.078 | 3 |
| T = 64 | 0.065 | 0.037 | 0.075 | 3 |

Assumptions: strict or tie-averaged ranks, uniform subsets without replacement, and grades in [0,1].

What this buys:
- one lemma replaces two ad hoc displays;
- it explains why Theorem 3's grids crowd near T−1 and omit T ("its last report nearly isolates rank one");
- it gives any reader a two-line certificate.

It is an exact sample-level identity and carries no population content.

### B. The flagship GPQA winner is a sample-level fact with no population evidence (overlooked implication)

The archived F₃₂ gap is 246.5 − 243 = 3.5 rows out of 512.

Take the most favorable unit-row case: four discordant rows, all favoring Athene. An exact paired sign test gives two-sided p = 1/8. Reaching p < 0.05 needs at least six one-sided discordant rows, which is more than the net gap. Only an atypical concentration on tie-split half-credit rows could do better; for example, seven +0.5 rows give p ≈ 0.016. Clustering across 301 prompts makes all of this worse.

The completions in Figure 1 move each judge by 4–10 rows. The demonstrated reporting ambiguity is therefore the same size as row-level sampling noise.

Unresolved: the actual discordance count is not reported. The paper should report it.

The section 4.1 certificate is correct and remains an excellent pedagogical inverse. It must be presented as a statement about the archived answers. The title question "Which reward model wins at 32?" currently invites a population reading.

### C. A combined Theorem 1 + Theorem 2 corollary

Appendix G gives, at T = 64 and K = 50, B^file > 3.859 pp. That bound already includes every indexed pair file and rounded powers of two up to 64. It also states that the construction supplies a common transcript for the decision lower bound.

Read together: even a lab that publishes all balanced pair files *and* powers of two can leave a deterministic chooser facing a worst-case loss above **7.7 pp** at K = 50. This is a striking, quotable consequence, but it is worst-case on synthetic balanced pools. Before claiming it, state the J-judge lower bound explicitly in the file setting.

A smaller related point: Table 3 shows that F₂ loses on 2/16 panels (IFEval 4.71, GaoKao 1.52 pp) and within-row AUC on 3/16 (0.61, 1.52, 5.46). By Theorem 1, choosing between these is choosing between extrapolations of the same best-of-two information. Present this as a convenience-sample observation only.

## 4. Repackaging

**Title.** *Pairwise Accuracy Is Best-of-Two: What Reward-Model Reports Can Certify at Larger Budgets*

**Central claim for readers.** Pairwise tests of judges, however exhaustive, determine selection accuracy only for one or two candidates. Beyond that, published summaries can fit opposite winners on the same answers. A few well-placed best-of-K columns restore exact certificates on the evaluated answers. On real panels the worst case is rare, and certificates do not transfer to new prompts.

**Draft abstract (about 150 words).**
Reward models are compared by pairwise accuracy but deployed to pick the best of K answers. We ask what such reports certify about best-of-K accuracy on the same evaluated answers. We prove that pooled pair totals, even over every balanced matching, determine selection accuracy only at K = 1 and 2, and we characterize all identifiable averages. On the public PPE GPQA panel, two score completions match every displayed pair score and all sixteen early columns to two decimals yet reverse the winner at 32 by 2.25 points. Conversely, an exact Newton remainder certifies decisions from near-endpoint columns, and minimax placements recover every budget at T = 32 within 0.05 points using ten rounded columns. Auditing two published tables resolves 246 of 247 and 22 of 900 omitted decisions. Across sixteen panels, judge orders rarely cross beyond prompt noise; certificates concern evaluated answers, not new prompts.

**Must stay from version 6:**
- Figure 1 together with the 29–31 inverse;
- Theorem 1 and its full proof;
- Theorems 2–3 with the rational certificates;
- the GPQA verifiers (pinned inputs, arithmetic-only);
- the Abdaljalil audit, including the explicit two-panel ambiguity at K = 3;
- the Table 3 census;
- every negative, stated plainly: interpolation correct, WMT failed, 8/120, monotone 16/120, the call-cap null.

**Cut or move to the appendix:**
- held-out choice (25.59%), which Appendix D shows is mostly prompt interaction;
- the call-cap study, kept as a one-sentence negative with a pointer;
- the RB2 aside;
- the same-generator variant;
- the sparse certificates (Appendix L);
- most of Section 2.1, compressed to one paragraph: adversarial rematching can produce any order, while random rematching essentially never does.

**Rewrite the prose.** It is telegraphic, and terms like "decisions," "units," "swaps" and "legal choices" are undefined. Define notation once and carry a single running example.

**Eight-page plan:**

| Page(s) | Content |
|---|---|
| 1 | Intro: Figure 1, the inverse, an explicit sample-versus-population sentence |
| 2–3 | Setup, the four-answer example, Theorem 1 with circle intuition, corollary on F₂ vs AUC vs PPE weighting |
| 4 | GPQA realization, compressed: completions, cost of change, randomization |
| 5 | Newton lemma, interval reader, Theorem 2, Theorem 3 with Table 1, Corollary C |
| 6 | Published-table audits |
| 7 | Empirical calibration: census, masked grids (labeled as easy panels), monotonicity, WMT, GPQA deduction B, prompt versus reporting uncertainty |
| 8 | Related work with sharp delineation; reporting standard; limitations |

**The one future test I would fund.**
- **Setup.** Use fresh panels created after a public lock. Include at least two task families selected to be crossing-rich, with T = 32 and new judges.
- **Comparison.** For every judge pair and K = 3…32, compare (i) the joint gap interval from a rounded powers-of-two table plus F₁ against (ii) the full-data paired cluster-bootstrap 95% band for the gap, simultaneous within the panel.
- **Decision rule.** Call a cell *reporting-binding* when the table leaves the sign open but the full-data paired band excludes zero. Report the binding rate among population-resolved cells, for powers of two and for the designed grid.
- **Success.** At least 10% binding on each family, and the designed grid reduces binding. This would make certification matter at the population level.
- **Failure.** Under 1% on both families. The theory stands, but the practical recommendation collapses to "print the target column." The paper should commit in advance to reporting either outcome.
