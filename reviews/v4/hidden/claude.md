# Decision memo: direction after recognition-2

*This is a research-program judgment, not a manuscript score. "Existing" refers to results in the attached files. "Prospective" refers to experiments not yet run.*

## 1. Decision

**Keep the one-token paper (A) as the protected submission. Split the projects. Do not recenter the paper on hidden dependencies (B).** Run C only behind a cheap gate.

**Why not B.** The recognition-2 evidence is mostly negative or already familiar:

- The MATH-tie forecast lost to the "unchanged" baseline on both GenSelect (MAE 67.1 vs 60.1) and APPS (68.4 vs 67.3).
- The historical tie offset reduced accuracy in all six teacher–workload cells.
- The evaluation support floor failed twice.
- Isolated ranking is matched or beaten by "parseable" and "shorter" rules.
- Two-order pooling helps, but that is standard practice.

None of this supports recentering.

**Strongest observation.** It is still the existing one: moving credit one token past the first divergence collapses 456 problems to two. Among the new results, the most robust is Qwen3-14B's sign flip under reversed numbering. It appears on GenSelect (−27.3 → +99.4) and APPS (−17.7 → +96.7) and survives the unrestricted top token. The archive finding also belongs in A's collection section. The rewrite screen correlates with position, so shuffling only screenable rows increases imbalance (length 3: 36.0% → 38.3% against a 33.3% target).

**Most dangerous alternative explanation.** All the new dependence may be inference-time label/position binding. Two-order pooling already removes it, and nothing about content–position pairing reaches a student trained on valid targets beyond marginal counts. For A specifically, the danger is that the extreme assignment shows capability, not consequence. Your own collection numbers point that way: +3.2 for Qwen and an uncertain +0.8 for OLMo.

**Would I advocate this as a standout ACL paper?** Not on current evidence. A is a clean, narrow causal identification with a weak prevalence story. The ceiling is different. If the prevalence bridge in §4 succeeds in two families, a spotlight case is plausible. Outstanding Paper would additionally need a realistic external pipeline and a fix that beats the mundane ones.

## 2. Trying to falsify 215/215

- **Aggregation.** 33/33 switches with a zero marginal gap is ordinary aggregation cancellation. A per-question consistency rate (203/269 = 75.5%) flags it immediately, and you concede this.
- **Arithmetic identities.** P = +41.3 and L = −41.3 is the identity ordinary gap = P + L applied to four cells. The cancellation reflects how two opposing biases happen to net out, not a mechanism.
- **Label binding.** Reversed numbering ("2 then 1") invites a legitimate ordinal reading. Option-ID selection bias in MCQ and position bias in LLM judges are established phenomena (e.g., Zheng et al.; Wang et al., cited from my own knowledge rather than your evidence). Without a semantic-control interface, the 82.5 pp gap cannot separate misbinding from reasonable interpretation.
- **Skewed proposers.** Phi-4 passes 252 of 269 disagreements, so "passing" is nearly "Phi-4." You partly address this: the split is 29/31 with Phi-4 fixed. The fatal point is practical. Phi-4 alone scores 54.7%, above every selector configuration (four-view pooling reaches at most 51.9%).
- **Grade leak.** APPS statements contain examples, the selector can mentally execute them, correctness is relative to this suite, and contamination is unmeasured.
- **Prompting.** Two-order pooling, which already improved all six cells, is the obvious remedy.
- **Prior work.** Shuffling to reduce reliance on position (Ma et al.) and verified teacher filtering (AIMO-2) are both established.
- **Scale.** Adding models or banks to this observation does not make it conceptually new.

**The single comparison that would most change my mind:** students trained on *logged* versus *within-stratum permuted* accepted displays, with identical marginals and targets. The test is whether the logged arm inherits the teacher's question-level switch direction on held-out problems with unseen proposers.

## 3. Decisive test (C, gated)

**Gate (no training).** On a fresh, powered bank, train a probe to predict the logged accepted position from student-visible features on held-out stems. Compare it with the same probe on permuted labels.

- **Stop C** if the excess held-out AUC has a 90% CI including 0.5, or is below 0.55.
- **Bank choice.** MATH at 18/256 Phi-4 conflicts cannot reach the roughly 900 independent conflict questions your planning model needs. Use code or a larger multi-proposer math pool.

**Randomized.** Display assignment across three arms:
1. Logged.
2. Within-stratum permutation, with strata of subject × passing proposer × list length × parseability. This preserves counts exactly and breaks content–position pairing.
3. Count-balanced.

Add a fourth arm, two-order-consistent acceptance at matched count. It addresses your third risk: post-hoc permutation keeps which records were accepted.

**Matched.** Hold these fixed across arms:
- stems, selected bytes, failed candidates and tie handling;
- index-only targets, which avoid rationale rewrites;
- token counts, update count, row order and seeds.

**Strongest mundane baseline.** The permuted arm is the baseline, evaluated with the student's own two-order pooling and alongside the best-solver baseline.

**Primary outcome.** On held-out ordinary-numbered problems where the teacher switches, measure the rate at which the student fails in the teacher's failing order. Report logged minus permuted.

**Unit of uncertainty.** Questions, with hierarchical resampling of questions and fit seeds. Use five seeds per arm and two families (Qwen plus one other).

**Stop rule.** Stop if, at about 900 independent conflict questions, the 90% CI upper bound for logged minus permuted is below 3 pp.

**Success criterion.** All of the following:
- logged minus permuted is at least 3 pp, with the CI excluding zero;
- the sign is the same in both families;
- the effect persists under two-order inference;
- the count-balanced arm does not remove it.

This links causally to learning from valid targets, because every target passes. The gate is cheap. The full answer needs one training configuration, not a sweep.

**High-upside alternative (preferred if the gate fails).** Test the one-token mechanism at natural prevalence:
1. In natural verified collections, measure how much position-correlated credit falls on first-divergence tokens.
2. Fine-tune with loss masked or randomized only at those tokens, a small fraction of all tokens, against whole-sequence shuffling.
3. Measure whether the identity of copied errors changes on held-out problems with unseen proposers.

This turns A's identification into a consequence.

## 4. What to run immediately and what to avoid

**Run now:**
- The prevalence bridge above.
- The C learnability gate.
- Revisions to A: add two-order pooling, the screen-imbalance result and an honest prevalence section.

**Avoid:**
- Further tie-profile forecasting.
- Historical offset calibration.
- Reversed numbering as a headline.
- Resuscitating the held 34-fit MATH pilot.
- Reanalysing the same 269 APPS pairs.
- Adding model families before the gate.

**What would make me advocate an Outstanding Paper:** At observed natural prevalence, in a realistic external procedure, with Qwen and an independent family, intervening only at first-divergence tokens changes which wrong program students copy. The change must be in an a-priori predicted direction, clear a 3 pp margin with question-level CIs excluding zero, and occur under ordinary numbering. Whole-sequence shuffling and two-order-consistent acceptance must fail to reproduce or remove it. That last condition is the bar: the effect must survive the fixes practitioners already use.
