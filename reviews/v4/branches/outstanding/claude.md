# Nomination memo, round two: split credit on real collections

**Decision today: neither.** No trained-student result exists yet. The single new measurement is frozen-model sensitivity on reused development groups.

## 1. The finding that would change my mind

**Provisional headline, hypothetical:** *When a model is trained to select from naturally collected candidate lists, its order-dependent errors are set at the under-0.1% of target tokens where accepted solutions diverge. A statistic computed from the training data alone predicts those errors, and equalizing credit only at those tokens prevents them on fresh problems, proposers and model families.*

**Reevaluating my earlier position.** The same-step diagnostic is the inference-layer analogue of the structural test I requested. It is positive in both families: +0.567 nats for Qwen [0.432, 0.720] and +0.319 for OLMo [0.206, 0.430]. That raises my prior that later splits are not redundant when the model reads the list. It does not touch learning, for four reasons:

- The 256 lists are constructed from excluded development groups.
- No student was trained.
- No downstream errors were measured.
- Difficulty is entangled with the contrast. The B token is harder to predict, and Qwen's interaction falls to +0.170 on loss-matched questions.

I keep my earlier ordering. The later-split question stays a subsection. The real bet is whether split credit governs real collections at all.

One prior cuts against the split hypothesis. Redrawing the first-split *label* on GenSelect moved the gap only 0.5 and 0.6 points. The pilot's split arm changes the *context*, not the label, so the two interventions differ. Still, a large split effect would need to explain why the label-only change did so little.

**Thresholds.**

- **Oral:** localization replicated on independent natural data, plus a trained same-depth test.
- **Outstanding Paper:** localization plus a consequence practitioners would act on. That means one of two things:
  - a fix that beats the strongest cheap remedy on complete workloads, or
  - a preregistered, data-only audit that predicts the size of the order bias in unseen collections before any training.

## 2. Smallest sufficient sequence

**Rules that apply throughout:**

- **Fresh data only.** Use no GenSelect development groups, none of the 640 old test questions, and none of APPS, LiveCodeBench-v-dev, BIRD/Spider dev or the GSM8K training split. Deduplicate against OpenMathReasoning by n-gram overlap on problem text.
- **Domains.** Math lists from the MATH training split, evaluated on the MATH test split. Code lists from LiveCodeBench problems released after the last development release, with EvalPlus (MBPP+) as secondary.
- **Proposers.** Training lists come from Qwen2.5-7B, Llama 3.1 8B and Phi-4 proposals. Evaluation lists come from disjoint proposers, for example Gemma 3 and Mistral Small.
- **Natural data.** The teacher's choice, list length and split structure are left as collected.
- **Students.** Qwen3-8B, OLMo 3 7B, and one more independent family named before results (Llama 3.1 8B or Gemma 3). Use the same rank-16, one-epoch runner as the pilot.
- **Uncertainty unit.** Test problem clustered by stem, crossed with independent fits (seed, data order, adapter initialization). Training lists are never outcomes.
  - Use 5 seeds for confirmatory contrasts. The pilot's null false-positive rates of 4.2% and 3.0% with three seeds show the crossed bootstrap is fragile at n=3.
  - Require the sign to agree in every seed, not just a positive bootstrap bound.
- **Power.** Re-simulate power using the pilot's new-arm variance. That is the pilot's main value beyond its direction.

| Step | Arms | Primary endpoint | Worth pursuing / stop | Fits | Status |
|---|---|---|---|---|---|
| **E1 W-screen** | logged, full (passing solutions reflected within slots) | W = G(logged) − G(full) on fresh single-passer lists with ≥3 candidates, ≥600 per domain; natural-order accuracy secondary | Continue if W ≥ 10 pp with LB > 0 in both families. Stop the real-log line if UB < 5 pp | 2×2×3 = 12, math only | Indispensable |
| **E2 Localization** | split, rest, **surprisal-matched non-split placebo** (same token count and base-model loss distribution) | D = G(rest) − G(split), plus split − placebo | split recovers ≥ ½·W; D and split − placebo LB > 0; every seed same sign; both families | 3 arms × 3 families × 5 seeds ≈ 45, then code ≈ 30 | Indispensable |
| **E3 Same-depth trained test** | B_late vs B_early at the same step t, identical A bytes, credit to slot i vs j; plus a non-passing B_late arm | C_late − C_early on held-out conflicts; copy-direction errors with predicted wrong outputs | C_late − C_early ≥ ⅓ of the same-setup first-split effect, LB > 0 in both families. Non-passing should match passing. Stop the depth claim if UB < ⅓ | 6 × 2 × 3 = 36 | Indispensable for the mechanism claim; cut if only the fix is pursued |
| **E4 Fix vs cheap remedy** | logged; split-only shared credit (all splits); random-permutation augmentation at matched compute; Draw. Inference arm: two-order with execution agreement | Accuracy on **all** incoming problems in natural proposer order, plus worst-of-orders | ≥ 2 pp worst-order gain over the best remedy, paired LB > 0, mean non-inferior within 1 pp, both domains, ≥2 families | 4 × 3 × 2 × 3 = 72 | Needed for nomination via the fix route |
| **E5 Audit (alternative)** | logged vs full on ≥6 collections (3 collectors × 2 domains) with different natural positional skew | Preregistered rank correlation between the data-only split-mass statistic and W | Spearman LB > 0, with the statistic beating teacher first-slot rate as a predictor | 6 × 2 × 2 × 3 = 72 | Substitutes for E4 |

E3 is necessarily constructed data. Before training on it, run the frozen diagnostic on the fresh constructed items as a cheap screen. Be honest about E4's prior: on earlier data, Shared never beat Draw, and fixed solver priority was competitive.

**How the next step depends on the pilot:**

- **Pilot favors split** (D and W LB > 0, both families): run E1, then E2 with the placebo.
- **Pilot favors complement** (D UB < 0): drop the split localization. Divide the complement on fresh data into two parts:
  - the shared prefix before the first split, which carries no slot identity in the target, and
  - the post-commit continuation, which uniquely matches one slot.

  If the continuation carries the effect, that contradicts the controlled 2×2 result (≤15.8 pp from later tokens). Explaining that contradiction is itself a sound paper. Run E5 using span-level predictors such as copied length and distance.
- **Mixed across families:** do not pool. Add the third family to E1 before anything else. A family-specific mechanism caps the package at oral.
- **Inconclusive:** the power analysis says D lies below roughly 15–22 pp. Add no seeds to the 139-question stratum. Run E1 with the larger fresh evaluation. If W itself is small there, stop.

## 3. Judgments on the hypothetical packages

| Package | Judgment | Binding gap |
|---|---|---|
| **A**: replicated localization, same-depth causal test, predicted downstream mistakes | **Oral only** | A rigorous mechanism whose consequences remain bounded by cheap remedies such as permutation augmentation and two-order inference. A reader learns *why*, but not what to do differently. |
| **A + E5 audit** | **Nominate** | A data-only forecast of trained bias across unseen collections is broadly useful without a superior fix. This is the case where discovery alone suffices. |
| **B**: A plus prospective gain over the strongest cheap remedy on full workloads, unseen proposers, multiple domains, two families | **Nominate** | Valid only if the gain holds on complete workloads, not on the conditional multiway stratum, and only if split-only credit beats permutation augmentation at matched compute. If the gain appears only in worst-order accuracy, with no mean-accuracy benefit, I would downgrade to oral. |
| **C**: B plus a reproduced external pipeline and a larger student or different adaptation regime | **Nominate** | Adds external validity but does not change my decision. C without B's margin over cheap remedies would be oral only. |
| **Alternative**: a robust complement-carries-it result | **Oral only**, or nominate if paired with E5 | A clean correction showing the token-level mechanism does not govern real collections is valuable. It needs a predictive replacement to be exceptional. |

## 4. Mundane explanation, kill result and allocation

**Strongest mundane explanation still standing: loss mass, not decision structure.** Split tokens are high-surprisal onsets of a long copy. Reflecting any high-loss tokens might move the gap as much. The frozen diagnostic is consistent with this: the B token is harder to predict, and the Qwen effect shrinks under loss matching. Secondary explanations:

- the post hoc selection of the 139-question stratum, and
- the teacher's 57.1% first-slot preference, which may reflect quality rather than position.

**Kill result:** on fresh natural lists, the surprisal-matched placebo moves the gap as much as split reflection, within the interval. Separately, a fresh-data W UB below 5 pp would remove the phenomenon itself.

**Allocation, in priority order:**

1. Let the pilot finish untouched. Generate fresh proposals and lists (inference minutes only).
2. Run E1 (12 fits).
3. Run E2 with the placebo (~45 fits).
4. Run E3 (36 fits).
5. Run E4 or E5, whichever the results support (~72 fits).

**Avoid spending on:**

- extra seeds on the 139-question stratum
- later-only trials on the 148 or 67 lists
- 14–32B scale-ups before E2
- native replay of the 1,536 development groups
- more frozen-model diagnostics
- reviving the lexical predictor
- mediation ratios
- GSM8K
- pipeline reproduction (C) before B exists
