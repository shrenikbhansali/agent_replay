# Decision memo: verified-display-v1

| Decision | Verdict |
|---|---|
| Ready for a development pilot? | **Conditional yes.** Proceed with D0, then the 24-fit mathematics pilot after the safeguards below. |
| Ready to freeze confirmation? | **No.** The causal controls, precision calculation and forecasting competition need substantive revisions. |
| Scientific ceiling under a valid design? | **Yes for a strong ACL submission; conditional yes for my Outstanding Paper advocacy.** |

The pivot away from making natural one-token effects carry the paper is scientifically sound. A convincing discovery would be that **the verified examples responsible for learning a positional preference are not necessarily those worth changing to prevent errors**, and that a prospective collection audit can exploit this distinction. The current plan could establish a useful empirical ordering of policies without establishing that stronger discovery.

Everything below concerns design. The earlier results motivate hypotheses; they do not establish their likely confirmation rates.

## 1. The most convincing false success

Consider a copier with a fixed content scorer. On one-pass conflicts, suppose the correct candidate's content score exceeds the incorrect candidate's by 2 on 60% of problems and trails by 1 on the remainder. The copier adds a bonus \(b\) to whichever candidate appears first. Training changes **only that bonus**, never content discrimination.

Under fair evaluation orders, the following hypothetical results follow exactly:

| Policy | First-slot bonus | Accuracy | Absolute order gap |
|---|---:|---:|---:|
| L | 2.3 | 50% | 100 pp |
| S | 1.8 | 80% | 40 pp |
| T | 0.5 | 60% | 0 pp |
| B | 0 | 60% | 0 pp |

All four primary contrasts succeed. Nonconflict accuracy could be identical throughout. H could preserve the original bonus, P could partially attenuate it, and R could show negligible variability. The apparent discovery survives surprisingly many proposed safeguards.

The explanation is that moderate position dependence accidentally overrides systematically mistaken content preferences without overriding stronger correct preferences. This is a genuine utility effect, but not improved discrimination or evidence that singles teach a separate competence.

**Make this alternative compete.** Fit a development-locked, copy-only selector using fixed content margins and arm-dependent position offsets. Predict held-out choices, switches and utility. Promote the isolated discrimination comparisons of S against **both** L and T, including reversed label words, from diagnostics to explicit tests if claiming better discrimination. If the offset model predicts the effects and discrimination does not improve, describe position recalibration, not improved verification.

Three endpoint repairs are also necessary:

- \(K>0\) does not establish that T reduces sensitivity relative to L. Require that contrast explicitly.
- \(|G|\) measures net directional dependence. Equal numbers of opposite switches can produce zero. Report the unsigned grade-switch probability as a separate outcome.
- D covers all incoming problems; K covers conflicts. Decompose D by zero, one and two passes, and test the separation on the common conflict population as well. Otherwise formatting improvements elsewhere could supply the entire accuracy headline.

Keep original-display utility, but recognize that this is a newly randomized display, not a naturally observed deployment order. The two-order mean estimates expected accuracy under that randomization more precisely.

## 2. What selection and the controls actually identify

The single-success identity is correct: conditional on a fixed pair, fair presentation gives \(E[ZA]=(p_+-p_-)/2\). Recording rejected attempts and querying both orders are major improvements. The paired diagnostic should average the signed acceptance difference divided by two, including failures.

However, S randomizes presentation **among retained examples**. It cannot repair the missing rejected examples or identify the effect of changing the entire acquisition process. Teacher comparisons also change accepted content. Keep those claims separate.

Further, a likelihood preference for the numbered response `1` can generate the selection effect. Cross physical order with randomized index labels on a diagnostic sample. If the effect follows the index rather than location, narrow the mechanism to the collection interface.

Retain incoming-normalized exposures, but distinguish them from learnable supervision. Report accepted-normalized quantities, distinct-token exposures excluding identical replies, and token-weighted sensitivity analyses. Opposing associations across proposers or difficulty strata can cancel. The registered E₁ slope is observational across collection cells; it neither establishes mediation nor tests the separate E₂-dominance prediction.

**H/P is useful but insufficient.** In a stratum with signed total \(d\) and size \(n\), P leaves expected total \((1-2m/n)d\). With 90 first and 10 last, H preserves 80; P leaves 48 in expectation, whereas S leaves zero. H necessarily swaps every minority-sign row. P does not. Consequently the policies change different content-position relationships despite equal movement. Completely one-sided strata supply no control whatsoever.

Before confirmation, specify minimum supported exposure and realized attenuation, without selecting favorable banks retrospectively. More decisively, replace the optional dose expansion with **randomized cue reinstatement**: independently assign accepted singles to balanced displays or to the original stratum-level skew, randomizing which content receives each position. Keep ties unchanged. This distinguishes the marginal cue from the original within-stratum content association.

R measures ordinary refitting churn, not generic augmentation or a matched causal null. Use it accordingly.

## 3. Before the pilot: three prerequisites

1. **Protect enrollment.** The registry is well conceived, but pilot-only registration conflicts operationally with reserving evaluation overlaps across all shards first. Have an independent process establish group membership and exclusions before development allocation, without releasing outcomes. Preserve uncertainty about unavailable historical IDs and pretraining. The 1,488 preliminary APPS rows do not establish sufficient eligible supply after supporting 128 additional development problems and up to 1,024 training rows across phases.

2. **Validate the actual interface and grader.** Implement the missing collection pipeline, counterbalanced teacher diagnostic, overflow rules, identical-target invariants and independent grading fixtures. Test standard input and class methods before code D1. Regrade any transformed candidate text. One hidden case and a correct boxed number are weak verification guarantees; retain reference-validated and stricter grading analyses.

3. **Resolve infrastructure.** The reported scratch headroom is approximately 1.7 GB; the pinned APPS test object alone is 1.29 GB. The grid checker verifies formats and optionally local model file sizes, not dataset contents or experimental correctness. Establish storage, digest verification, isolation and measured throughput first.

D1 should measure acceptance, actual updates, exposure support, discordance and cost—not determine which teacher deserves confirmation.

## 4. Before confirmation: precision, forecasting and comparisons

### Replication and precision

The fit arithmetic checks out: D1 comprises 48 fits across domains, D2 adds 240, D3 adds 36; C1 has 1,152 and teacher-independent C2 has 72. But 1,548 fits do not constitute 1,548 independent experiments.

Banks reuse training stems; teachers share proposals; students and fits reuse evaluation problems. Three banks per domain provide little information about bank variability. D2 provides only two for estimating it. Twenty thousand bootstrap draws cannot create missing replication. The absolute-gap estimator is also nonregular near zero and positively biased by sampling noise.

Require simulation of **joint paired outcomes**, preserving feasible transition probabilities, conflict prevalence, shared fits, bank heterogeneity and arm-specific switching. Check partial nulls and near-zero signed gaps, not just injected mean shifts. For perspective, even marginal 80% power for a 1 pp contrast under the proposed four-way correction requires approximately 0.30 pp standard error under a normal approximation. Joint success is harder.

Power the indispensable mechanistic and practical comparisons too. The six secondary tests omit some promised discrimination and moderation conclusions. Register a hierarchical claim structure, including what domain replication means beyond agreeing point-estimate signs. If precision fails, narrow claims rather than expanding automatically: the maximum grid entails **8,704 confirmation fits** before extensions or evaluation costs.

### Forecasting

D1–D2 supply only 24 seed-averaged decision cells, representing 12 teacher-domain-bank collections shared across students. That is exceptionally little independent variation for the proposed ridge interactions, calibration and transfer analyses. Leaving out teachers still shares banks and problems.

Simplify to a small prespecified exposure model and an otherwise identical exposure-ablated model. Specify separate targets for absolute accuracy and signed gaps; the current change model does not fully define them. Freeze all preprocessing, costs and predictions before confirmation student outcomes. Enforce the 256-row calibration exclusions, leaving 384 mathematics and 672 code development evaluation rows.

Compare against every constant policy, including T. Observed-oracle regret is optimistically benchmarked by a noisy maximum, although that maximum cancels in paired regret differences. Make those differences primary. Bill alternative grading even for logs-only forecasting.

### Baselines and scope

U, V and A have no development fits in the enumerated grid, yet the plan promises a development-selected strongest practical comparator. Add development versions or explicitly restrict that selection and test the others separately. Include a strong two-order selector and the calibrated copier.

The Granite/Phi proposer separation is useful. Qwen and OLMo teacher–student overlap remains; Gemma is one protocol-held-out collector, not a population of independent collectors. TACO contributes training data and is within-corpus transfer. None of these benchmarks establishes production prevalence.

I would defer X1–X3, the optional input-aware forecast and F1/F2. Spend the savings on independent banks, decisive controls and sufficiently precise evaluation.

## 5. Would I advocate for the paper?

**Yes, even with weak natural token localization and predominantly copying**, provided the repaired collection study establishes prospective, practically meaningful effects. Copying is an important deployment behavior; it need not masquerade as reasoning.

My decisive result would be the randomized reinstatement experiment on the held-out collector: restoring the measured single-success skew, independently of original content assignment, predictably restores the utility loss across both domains while targets remain fixed. A precise failure despite substantial reinstated exposure would substantially weaken the causal story.

For Outstanding Paper advocacy, I would additionally want a genuinely useful prospective decision rule beating simple fixed alternatives at comparable cost. The packet cannot establish novelty over existing verified-selection, post-acceptance shuffling, position-debiasing or generative-selection pipelines. That requires a separate literature and implementation audit. The potentially exceptional contribution is the demonstrated distinction between **what teaches a bias and what makes it costly**, not shuffling itself.
