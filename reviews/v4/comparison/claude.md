# Area-chair memo: four ACL long-paper manuscripts

## 1. Ranking

| Rank | Ms. | Identifying feature | Decisive reason |
|---|---|---|---|
| 1 | **D** | "One Token of Training Credit," long version with arithmetic (§5), headings (§6), single-label repair (§7) and released-list study (§8) | It makes the most original causal claim and supports it with an opposed design (§3 2×2 table, Table 9) and prespecified transfer (§4, Table 2). It also states its own limits sharply: weak effects on real logged data (§8, Table 45) and no gradient-matched advantage (App. L). |
| 2 | **A** | "Every Ranking," version with downstream cost (§8) and best-of-K budget (§9) | Every main claim rests on exact, checkable certificates. Its probabilistic results are calibrated. It adds a user-level consequence (Table 24) and a rescoring robustness test (App. K). |
| 3 | **B** | "One Token," shorter version with inference token exchange in the main text (§5) | It has the same core as D. However, §7 rests on one fit (Table 5: "One-seed pilots"; Table 37: "One fit"). Its headline result (98.6% vs 5.1%) also lacks a symmetric-training control. |
| 4 | **C** | "Every Ranking," shorter version ending at the second-pass design (§7) | It has the same certificates as A. It lacks any downstream consequence and any rescoring check. Its introduction duplicates the agenda: lines 051–066 and 067–080 both pose "three questions." |

**Margins and confidence**
- D over A: small margin, moderate confidence. A chair who weights exactness above novelty could reasonably swap them.
- A over B: modest margin.
- B over C: small margin.
- Within-pair orderings: high confidence.

**Submit unchanged: D.**

## 2. Same-topic pairs

### Token-credit pair: D is stronger than B

**Most consequential difference in claims.** B asks only whether credit at the first difference can install a slot preference. D also tests whether that preference survives realistic conditions, and the results cut against several of B's inferences.

- **Utility.** B concludes from one fit that redrawing the whole target "does better… in five of six panels" (B §7, Table 5).
  - D reruns this with three paired seeds (D §7; Table 40; Table 44). Sharing one label passes the joint test in four of six panels.
  - D's point estimates favour sharing for Qwen and redrawing for OLMo on every task. B's five-of-six pattern does not survive.
- **Inference exchange.** B §5 reports that exchanging one token at j swaps grades in 98.6% of unequal pairs.
  - B has no symmetric-training arm, so this result localizes a test-time copying decision. It does not show that the training intervention produced that decision.
  - D App. I.1 (Table 39) supplies the missing control. On common events, symmetric writers exchange grades as often as opposed writers (2,202 vs 2,196). D states the exchange "cannot identify the source of a preference."
- **Real logs.** D §8 tests GenSelect lists.
  - Changing one label moves the order gap by only 0.5 and 0.6 points, and the sign varies across seeds.
  - Reversing the display gives Qwen +3.23 [0.78, 5.68] and OLMo +0.83 [−2.50, 4.17] (Table 45). The joint primary criterion fails (App. L).
- **Gradient matching.** In D App. L, after matching update magnitude, none of 24 comparisons clears the planned criteria. The first difference suffices at full strength but is not shown to be special per unit of update.
- **Arithmetic.** D §5 shows writers producing wrong numbers absent from the input (625 vs 8 reversals). This weakens a pure string-copy account.
  - The authors fairly note that the effect vanishes when only the final answer is requested (Table 3, "Final").
  - They also note that "selecting by position and then executing suffices."

**Most consequential difference in presentation.** B is focused, and its Table 3 is the clearest single exhibit in either version. D's main text carries roughly eight threads, which leaves each section thin. D also has two specific presentation problems:
- It moves the exchange study to App. H with no main-text pointer.
- Its abstract leads the released-list result with the secondary 3.2-point gain rather than the failed primary comparison. Table 45's own caption calls that emphasis retrospective.

**Import into D**
- B §5 and Table 3, condensed, placed next to the Table 39 symmetric caveat.
- B's sentence "Our evidence concerns choosing between supplied continuations."
- An abstract rewrite that reports the failed primary comparison.

**Tradeoff.** These additions need page budget. Moving D's student-inheritance paragraph and the heading derivation to the appendix would make room, at some loss of breadth in the main text.

### Ranking pair: A is stronger than C

**Most consequential difference in claims.** A connects possibility and probability to what a user actually experiences.
- **Downstream cost (A §8, Table 24).** On IFEval, two independent random tests choose different winners 25.59% of the time. One lab's choice passes and the other fails on 6.91% of held-out rows. Three tasks show no switches. A honestly notes that mean accuracy barely moves (64.45→64.77).
- **Rescoring (A App. K).** A re-scores the frozen six-judge designs.
  - Every requested winner survives on all 720 first-gap designs, but only 13 complete orders survive.
  - Under every-gap designs all 720 orders survive. Only four survive after an instruction change.
  - This is a sharply established limit on the six-judge certificates. C conditions those certificates on recorded scores (C App. H notes 25/1,152 sign changes) and never tests frozen designs.
- **Best-of-K budget (A §9).** The MBPP+ reversal (Table 3) comes from a subgroup chosen retrospectively, and the planned primary test failed (App. L). This section adds little credible evidence.

**Most consequential difference in presentation.** A removes C's duplicated agenda paragraph. However, A §9 shifts the topic from opponents to budgets, which dilutes the paper's coherence. C's abstract also states the constructive results that A drops:
- sharp six-judge margins of 4.47 and 0.65 pp;
- the finding that stronger difficulty controls fix the winner (Table 1, "Set" column).

**Import into A.** Take C's abstract framing of how to bound discretion and which controls fix the winner. Consider moving §9 to an appendix.

**Tradeoff.** §9 is A's only reach beyond pair accuracy. Cutting it narrows scope but sharpens the paper.

## 3. Top choice against the other topic

**Why D beats A.** D shows a counterintuitive, well-controlled mechanism:
- One token of credit outweighs roughly 109 opposing continuation targets on Python (§3).
- That credit produces 1,034 predicted paired errors and zero mirror cases (Table 1).
- §6 shows that a heading choice can teach a slot preference under greedy decoding even when every program, heading and token marginal is matched. Count-based data audits would miss this.
- D's limits are established experimentally rather than asserted.

A's striking headline requires score access. A's own analysis shows that random pairing almost never moves the GPQA leader (runner-up wins with probability 1.41×10⁻⁶). Its tools are classical (Hoeffding, Hakimi), and its main recommendation, releasing the realized pairings, is sound but incremental. A's exactness is a genuine advantage, which is why the gap is small.

**Oral potential**
- **D:** strong, provided the main text is tightened. Figure 1 and the opposed experiment make a clear talk.
- **A:** plausible. Figure 1 is compelling for an evaluation audience.

**Outstanding-paper potential**
- **D:** not as submitted. Its own §8 shows weak external validity. The study uses only LoRA on 7–8B models, relies on artificial 2/0 loss weights, and has a sprawling main text.
- **A:** unlikely. The demonstrated stakes are small, the methods are classical, and §9 is a tangent.

**Highest ceiling: D.**
- **Result that would change my judgment:** a preregistered, multi-seed, multi-family study on naturally logged selection or aggregation data, ideally with full fine-tuning at larger scale. It would need to show:
  - that the collector's own tie convention at the first disputed token, with no artificial reweighting, yields a resolved copy-direction gap and a held-out accuracy change;
  - that a token-level repair beats whole-target redraw on worse-order accuracy.
- **Outcome that would count against it:** natural-log effects staying in the sign-unstable 0.5–0.6-point range of §8, or gradient-matched comparisons (App. L) continuing to show no per-update advantage. Either would leave D as a demonstration that the dependence can be installed, not evidence of a pipeline risk.

## 4. Errors versus uncertainty

**Presentation errors**
- C duplicates its introductory agenda paragraph.
- D's main text never references its inference-exchange appendix (H).

**Emphasis concerns (not errors)**
- D's abstract leads with a secondary endpoint.
- A §9 rests on a retrospectively chosen subgroup.

**Acknowledged uncertainty**
- D: three seeds only; the linked APPS·OLMo lower bound is just 1.6 pp (Table 26); the larger-writer comparisons are single-seed (Table 19).
- A: numerical fragility of the joint-judge certificates (App. K).

I found no internal numerical contradictions in the checked tables of any manuscript.
