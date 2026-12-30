# Research memo: Paper D, "One Token of Training Credit…"

## 0. Bottom line

The one-token result is a strong instrument but not yet a discovery. On its own it is close to what the chain rule plus a near-pure copy regime predicts. After the first difference j, the prefix identifies the program, so later credit mostly teaches "continue what you started." The 2×2 factorial and the prespecified transfer make a **clear oral**: localized, opposed, replicated on new proposers, with zero mirror events.

An **outstanding** paper needs a claim about how the field builds data. The claim would be that verified selection pipelines silently transmit the selector's tie preference into students' errors, and that this can be forecast and removed. The current evidence points there but does not establish it:

- The natural one-label effects are null. Logged minus Draw is roughly [−6, 6] pp.
- The large real-data effects come from the display–reply association. They come from long lists (26–30 pp) and a sensitivity-selected judge (28.5 pp), not from one token.

## 1. Target discovery, routes, and choice

**One-sentence target.** When verified multi-candidate outputs are distilled into a model, the selector's tie-breaking preference reaches the student through the association between displayed position and chosen reply at the points where correct answers diverge. Answer-and-grade audits cannot see this channel. It can be forecast from the log before training, and re-randomizing display after selection removes it at no cost.

**What would change.**
- *Practice.* GenSelect-style and aggregation SFT, LLM-judge distillation, and code-review assistants would log display order, re-randomize it after selection, and audit display-conditional statistics rather than "each correct answer appears equally often."
- *Understanding.* SFT on tied data learns branch-conditional choice policies. Matching marginals does not make a model neutral, and greedy decoding composes those conditionals in ways counts cannot reveal. The heading construction (§6) and the ρ-sweep crossover near 3/4 (Table 28) already show this in principle.

**Best skeptical explanation still standing.** The writers copy more than 96% of the time. In that regime, "branch-point credit" is just "slot choice," and the effect is a learnable position heuristic that teacher forcing localizes by identity. In natural logs the selector's position preference may be confounded with quality: GenSelect's 57.1% first-pass rate may reflect better early solutions. It may also be too weak at natural tie rates to matter. Nothing yet shows that the phenomenon survives repair-heavy generation, sampling, or full fine-tuning.

**Routes compared on the same criteria.**

| Criterion | **A. Inheritance through real selection pipelines** | **B. Branch-conditional learning law** | C. Incidental-cue inheritance in multi-solution SFT without displayed candidates |
|---|---|---|---|
| Importance if true | High: affects how distillation data are built | Medium-high: explains what SFT learns from ties | High but diffuse |
| Novelty over position-bias literature | Medium; novelty lies in the forecastable, audit-invisible channel | High; quantitative prediction of learned policies | High |
| Survives weak natural one-token effects | Yes; the claim is display association, not one token | Yes; artificial weights are legitimate here | Unknown |
| Feasibility on an academic cluster | Good; existing pipelines and GenSelect arms | Good; mostly extends existing code | Poor; new paper |
| Main risk | Natural dose too small to resolve with seed noise | Seen as "expected" unless the predictions are quantitative and cross regimes | Scope creep |
| Skeptic it defeats | Quality-confounded selection, via fixed-reply re-randomization | Copy-regime triviality, *if* extended to repair and sampling | — |

**Lead: A.** It is the only route where success changes practice, and the decisive controls already exist in prototype: fixed-reply display reversal, the long-list follow-up, and the frozen judge forecast (2.58 vs 4.47 pp MAE).

**Fallback: B**, chosen if the natural dose is too small to resolve. It still yields a strong oral if the law predicts *curves* rather than signs across decoding rules and fine-tuning regimes.

C is a different paper.

**Necessary propositions for A.**
1. Realistic selectors show tie-position preferences that are not explained by position–quality correlation.
2. Students inherit these preferences as order gaps that produce wrong copies on held-out conflicts.
3. A display-conditional log statistic forecasts the inherited gap, and display-pooled counts do not.
4. Re-randomizing display at a fixed reply removes the gap without loss of accuracy.

**Optional or supporting.**
- One-token localization: the mechanistic explanation, carried by the existing 2×2.
- Arithmetic: scope evidence only.
- Shared-credit repair: honest negative.
- Student inheritance.
- Larger writers.

## 2. Discriminating test for the lead

**Data-generating process.**
- Produce k candidates per training problem from several open solvers, with display order randomized at generation and logged.
- Use a prespecified panel of realistic selectors, chosen by an inclusion rule and not for sensitivity:
  - a first-passing convention;
  - several untuned instruction judges from different families;
  - the released GenSelect choices, *assuming* GenSelect candidate order was random at generation, which needs verification.
- Apply verification filtering after selection, as real rejection sampling does.
- Train the student with ordinary whole-reply loss at the **natural** tie rate and the natural mix of single winners. Do not inflate ties to 70% and do not use 2/0 weights.

**Domains, families, and benchmarks.**
- Domains: math, code, and SQL.
- At least one evaluation benchmark per domain that was never opened during development. Treat GSM8K, BIRD, Spider, APPS, HumanEval+, and MBPP+ as development; candidates such as MATH or BigCodeBench are suggestions only.
- Students: Qwen3 and OLMo 3, plus at least one further family (Llama, Gemma, Mistral, or Granite) not used as a selector.
- Include one full-fine-tuning arm alongside LoRA.

**Arms.** Every arm uses identical reply tokens, batches, and loss denominators.
1. **Logged**: display as the selector saw it.
2. **Re-randomized**: display redrawn after selection, reply fixed. This is the primary contrast; it separates position association from content selection.
3. **Dose**: a fraction f ∈ {¼, ½, ¾} of ties keep the logged display. This gives a causal dose curve.
4. **Branch-only restore**: re-randomize only the association at the first divergence, as in the existing Restore arm. This tests whether localization holds in natural data.
5. **Baselines**: the unadapted model, the strongest single proposer, a fixed solver priority with a visible check, and whole-reply uniform redraw.

**Primary outcome.**
- C = ½(G_Logged − G_Rerandomized) on **all** held-out one-passer conflicts, with denominator = conflicts × both orders × seeds.
- Do not condition on joint solo success.
- Report the predicted-direction versus mirror wrong-copy counts beside it.
- Co-primary utility: worst-order and mean accuracy on the complete workload against the baselines above.

**Prospective prediction.**
- Before any training, freeze a forecast of C per selector × domain × family. Compute it from a display-conditional dose: tie frequency × the selector's display–choice association at the branch point, weighted by visitation.
- Predict a monotone dose curve.
- Predict that display-pooled counts carry no signal, since those counts are identical across Logged and Re-randomized by construction.
- Freeze the code, the benchmark split, the checkpoint (last step), and the decoding settings. Score greedy decoding and one temperature setting.

**Abandon the headline if** both of the following hold for prespecified selectors with clearly nonzero measured tie bias:
- the Logged-minus-Re-randomized contrast on unopened benchmarks is indistinguishable from zero;
- the dose curve shows that inheritance requires exposure well beyond natural logs.

The headline also fails if a display-pooled or quality-based predictor forecasts C as well as the display-conditional statistic. That result would make this ordinary selection, not association.

**Consequential versus cosmetic.**
- *Consequential*: a frozen forecast that succeeds on unseen domains and families at natural exposure, plus a free fix that improves worst-order accuracy against strong baselines.
- *Cosmetic*: more sizes, seeds, or benchmarks under artificial 2/0 weights on development cohorts.

## 3. Inference exchange and the symmetric control

**Justified statement.** In copy mode, the writer commits at the branch token. Forcing the other order's token at j swaps grades in 98.6% of unequal pairs, against 5.1% at j+1 and nearly zero at j−1. Symmetric writers execute this commitment just as faithfully on common events (2,202 vs 2,196). Training therefore changes *which* branch the writer enters and how often (58.4% vs 24.7% incidence), not *how* the commitment unfolds.

**Tempting overclaim.** "The one-token training intervention created a one-token decision variable," or "models decide at one token generally." The symmetric control refutes the first. The near-total copy regime bounds the second. The exchange is also conditioned on generated outputs, so it is not a causal estimate on a population independent of treatment.

**Exhibit.** One compact figure with exchange rates at j−1, j, and j+1 for opposed versus symmetric writers on common events, plus an incidence bar for each history. Its caption should read: "Training sets the choice; commitment is generic."

**Eight-page narrative.**
1. **Introduction (1 p).** Selection pipelines, ties, and the audit-invisible channel.
2. **Prefix tree and the counterexample (0.75 p).** The chain-rule identity, and the heading table showing matched counts with opposite greedy policies.
3. **Controlled mechanism (1.75 p).** This carries the "branch-point credit governs" claim because it is opposed, localized, and prespecified.
   - The 2×2 for one panel, plus Table 9.
   - FIRST, NEXT, and LATER.
   - The prespecified transfer (Table 2).
   - The ρ-crossover as the quantitative prediction.
   - The exchange figure.
4. **Natural pipelines (2.5 p).** This carries the importance claim.
   - The new forecast study: forecast, dose, fixed-reply re-randomization, baselines.
   - The existing GenSelect nulls, reported honestly, including the failed primary comparison.
5. **Repair (0.5 p).** Re-randomization versus shared credit versus whole redraw. Use the reconciled Tables 40/44 and state their aggregation rule.
6. **Scope (0.5 p).** Arithmetic is not pure string copying, but the effect collapses for final-answer-only prompts. State the boundaries: copy regime and greedy decoding.
7. **Related work and limitations (1 p).**

Move to the appendix: one-label GenSelect, student inheritance, larger writers, tag details, and the full exchange tables.

## 4. Analyses on existing data before training, by how much each could change the story

1. **Selector bias versus quality in GenSelect logs** (highest value). Check whether pass rate, length, or solver identity varies with position. Check whether single-success positions are skewed, and whether candidate order was random. If the first-position preference is explained by quality, proposition 1 fails as stated.
2. **Retrospective dose fit** on every existing GenSelect arm and the judge pipeline. Does the display-conditional dose order the observed contrasts, including the split between two-candidate lists (near zero) and long lists (26–30 pp), better than display-pooled counts or list length? This is the prototype of the frozen forecast. Note that the existing judge forecast came from a sensitivity-selected judge.
3. **Power from seed variance.** Use existing three-seed spreads to estimate the smallest natural C resolvable on the planned compute. That spread is roughly ±5–6 pp in the GenSelect intervals.
4. **Non-copy subset.** Compute C_FIRST on conflicts where neither assisted output exactly copies a proposal, and on the 299 non-copy disagreements. This decides whether fallback B can claim more than slot selection.
5. **Continuation entropy.** Measure teacher-forced loss at j versus later positions, and test whether it explains the nonzero later coefficients (APPS·OLMo 4.2 pp; Mistral APPS 12.1 pp).
6. **Symmetric null for paired errors.** Count opposite-direction paired errors between seed-paired symmetric writers. This is cheap and closes an open soundness question.

**Go/no-go rule.**
- **Go on A** if analysis 1 finds a position preference in some realistic selector beyond position–quality correlation, *and* analysis 2 shows the display-conditional dose beats pooled statistics retrospectively, *and* analysis 3 implies the forecast natural C is resolvable on available compute. Then run one domain × two families as a frozen pilot before scaling.
- **Switch to B** if the forecast natural dose falls below what seed noise can resolve, or if the bias is explained by quality. B then means quantitative ρ- and dose curves under greedy and sampling decoding, LoRA and full fine-tuning, and copy and repair regimes.
- **Rule of thumb for both routes:** a well-forecast null at natural exposure is still publishable evidence for B, while a large effect without a frozen forecast is only another demonstration. Spend scarce time on the frozen forecast first.
