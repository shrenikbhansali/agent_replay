# Follow-up decision memo: `verified-display-v2` (design only, no outcomes)

## Verdicts

- **Begin D0: Yes.** It needs no student fits. The all-shard registry, the MATH mirror check and the separate evaluator are now explicit gates.
- **Run D1 if its gates pass: Yes, conditionally.** Add one storage gate. By my estimate (not measured), a rank-16 LoRA on all attention and MLP projections of an 8B model is roughly 80–90 MB in BF16 and about twice that in FP32.
  - D1's 48 adapters plus staged APPS/TACO (about 3.8 GB) fit in 22.88 GiB.
  - All 408 development adapters (about 35 GB) do not fit, and confirmation adapters (about 180 GB) are far beyond it.
  - Fix an evaluate-then-delete retention rule, and measure checkpoint and optimizer peaks on fixtures.
- **Freeze confirmation: No.** The precision simulation, cost ceilings and interval certification are deferred by design. Two specification problems below would also likely force a stop or a misread.
- **Exceptional paper if successful: unlikely as designed.** It would be solid main-conference work with real methodological value: randomized post-acceptance identification, source controls and replacement proposers. I would not predict an award. Novelty still hinges on the unresolved question of whether post-acceptance shuffling is already routine.

## Concerns from v1 that are resolved

| v1 concern | v2 status |
|---|---|
| Utility metric confounded by the realized display draw | Fixed. Order-averaged primary utility. |
| Proposer identity as the hidden success cue | Addressed. Source and intactness strata plus a replacement-proposer panel are in the claim rule. |
| Dose explaining K | Addressed. Dose-matched Tm. |
| Order-dependent rows not separated | Addressed. Sd/Sr adopted. |
| Absolute G biasing K toward zero | Fixed. Signed G orientation. |
| TACO/APPS deduplication | Fixed. All-shard deduplication. |
| Forecast overclaimed; regret inflated by winner's curse | Fixed. Forecast demoted; regret replaced by paired comparators. |
| Hard-coded 324 in the checker | Fixed. |
| Automatic 1 pp workload target | Removed. |

I re-derived the grid by hand: D = 408, C = 136 per bank and seed (2,040 at 5 × 3), X = 288, F = 156, and 8,704 fits at 8 × 8. All are consistent.

**Still open:**
- Omni-MATH and MATH-500 are pinned by Git blob only, with no SHA-256.
- There is no check of how many Omni-MATH items have zero passing proposals.
- R−L is not registered as a must-fail calibration.
- The checker binds no cost.
- X2's students (Qwen3-14B, Mistral) are also the replacement proposers.

## Most consequential remaining flaw

The designated key causal test is aimed at the wrong outcome. That leaves mechanism claims resting on a confounded contrast.

**J0 versus J1 is weak on order-averaged accuracy.** J0−J1 changes only the stratum-level passer-first count. That count difference is plausibly small, so the 32-differing-row floor may fail, especially for Gemma.

Under a simple content-margin-plus-position-offset model, accuracy averaged over both orders is 0.5·[Φ(μ+b) + Φ(μ−b)]. A count skew moves this only second-order in the offset b. Oriented G and W, by contrast, respond to b at first order. So C(J0) − C(J1) is close to null by construction.

**Sd versus Sr is then read as mechanism evidence.** But "dependent" and "robust" are deterministic properties of content. Dependent rows are, by definition, the ones the teacher finds ambiguous. Sd > Sr can therefore arise from display variation on hard rows, which is generic augmentation weighted by difficulty, with no cue removal. The protocol acknowledges the difficulty difference but cannot remove it. Matching on teacher margin destroys overlap, because dependent rows have near-zero margins.

**The resulting false success:** "S removes a taught cue," when the evidence only shows that redrawing ambiguous examples helps.

## Three fixes, in priority order

1. **Retarget and amplify the J test.** Make oriented G (and W) the primary J outcome, with C secondary. Add one randomized exaggerated-skew arm, J2, with passer first in about 75–100% of rows within each stratum. That gives a dose-response slope in G from a directly manipulated variable. This makes **X4 avoidable**: X4 varies redraw fraction, a proxy, while J0/J1/J2 vary the skew itself. Treat J1−L as the pairing or shortcut test.
2. **Restructure inference before the simulation.** The claim rule is a conjunction, so it is an intersection-union test. Each conjunct can be tested at α, and Bonferroni across the conjuncts is unnecessary. Use instead:
   - a small primary family: C(S)−C(L), J1−L, and G slope across J0/J1/J2;
   - fixed-sequence gatekeeping for the localization and discrimination contrasts.

   Bonferroni over 21 contrasts, combined with bank-level t intervals on about 4 degrees of freedom and additive half-widths, will almost certainly fail the 80% joint-power requirement. The lock would then stop for statistical rather than scientific reasons.
3. **Bind cost and storage in the specification.** Add per-fit GPU hours, decoding cost, adapter retention and peak bytes to the JSON. Make the checker reject bank × seed choices whose projected footprint exceeds the measured ceiling. Flag the X2 overlap between students and replacement proposers.

## Scientific value versus award prospects

A clean null, such as "S gains vanish on intact, replacement-proposer conflicts," would still be publishable and useful. A positive J dose-response in G plus J1−L and Sd−Sr gains on replacement conflicts would be a genuinely strong causal result. The ceiling is the size and generality of the effect, which no design choice can guarantee.
