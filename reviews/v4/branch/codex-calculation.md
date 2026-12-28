## Decision

**I would submit a substantially rewritten paper about how supervision on equally correct intermediate calculations determines which mistakes a model subsequently computes.** Keep the program experiments as the foundation, not the headline.

My proposed title:

**When Correct Solutions Agree on the Answer but Teach Different Mistakes**

There is a substantially different scientific opportunity here. The original paper establishes unusually precise control over a copying preference. The new work asks whether training can establish a preference whose *consequences have never been supplied as answers*. That is a more consequential question for reasoning supervision.

I would defend the narrower version of this new paper today. I would reserve an Outstanding Paper argument for stronger evidence about how the preference governs subsequent computation.

## The first slide

> **We changed which correct calculation received credit. We never changed the correct total. On new problems, we could predict which incorrect total the model would calculate.**

Show the invoice example, not an aggregate bar chart.

| | Cedar | Maple |
|---|---:|---:|
| Bare price | 23 | 41 |
| Quoted price including fee | 18 + 12 | 20 + 28 |
| Correct training calculation | 30 → 71 | 48 → 71 |

The fee is seven. Both calculations are right. Both training histories see both calculations in both orders. Change credit at their first differing numerical token, leaving every total and subsequent training prefix untouched.

Now change Maple's quote to **20 + 25**.

One route gives 30 + 41 = **71**. The other gives 45 + 23 = **68**. Neither result is printed in the prompt. A model can check the quotes, ignore them and calculate independently, or follow an erroneous calculation.

The interesting finding is not that it sometimes follows the wrong quote. It is that **a convention learned where the distinction was immaterial to correctness predicts the direction of a new numerical error where it matters**.

Put beside this example the results when the model must show a subtotal and when it answers directly. That comparison is central to the discovery, not an inconvenient qualification.

## What the evidence establishes today

### 1. The original result supplies the causal foundation

The most convincing old experiment is the factorial comparison, not the token-exchange demonstration. On APPS with OLMo, holding later credit fixed, changing the first difference moves the advantage of putting the correct proposal first from +68.6 to −52.8 percentage points. Changing later credit instead gives +67.7 and −68.6, respectively (§3, Table 9). The first decision generally governs the direction despite extensive opposing supervision.

The paired evidence also checks out: 403 + 392 + 239 = **1,034** predicted errors in 957 × 6 = 5,742 problem–fit comparisons, versus no mirrors. The 456 distinct problems are 188 + 168 + 100 (Table 12). The 998 in Table 1 require both wrong copies; the 984 obtained by summing Table 12's *Four* column additionally require both assisted successes to match. These are different events.

The independent-proposer replication gives 34 + 27 + 65 + 57 = **183/666**, with no NEXT events (Tables 2, 23).

But the copying explanation is exceptionally strong. Among the 7,002 inference disagreements, 6,703 already reproduce both proposals. On common exact-copy instances, symmetric writers exchange grades 2,202/2,221 times, versus 2,196/2,221 for opposed writers (§5, Table 38). The spectacular exchange result explains how easily an existing copy can be redirected, not why the preference was learned.

### 2. Computed consequences are the genuine advance

The invoice results are substantially more interesting than another programming benchmark.

Here \(C\) is half the difference between training histories in the accuracy advantage of putting the valid quote first. It measures sensitivity to supervision, not an accuracy improvement.

| Invoice contrast, percentage points | Qwen | OLMo |
|---|---:|---:|
| FIRST, final correctness | 68.92 | 12.11 |
| NEXT, final correctness | 25.43 | −0.39 |
| FIRST minus NEXT | 43.49 | 12.50 |
| Favored exact wrong calculation | 64.63 | 9.51 |
| FIRST, direct answer | 0.13 | 0.09 |
| Pessimistic sampling lower bound | 48.29 | 3.49 |

These are three-fit results on 384 held-out families. For example, Qwen's FIRST numerator reconstructs as 620 + 512 + 456 = 1,588 signed successes over \(2\times384\times3=2,304\); NEXT gives 586, hence the difference of 1,002/2,304. OLMo gives 279 and −9 respectively. The wrong-computation contrasts are not percentages of individual problems exhibiting a complete reversal.

Three qualifications change the conclusion:

- **Neither family clears the entire registered invoice test.** OLMo's adjusted FIRST lower endpoint is 9.245, below the required 10. Qwen's valid-prefix residual interval [1.562, 7.639] is not contained within ±5.
- Qwen's NEXT effect is substantial and exceptionally consistent. The first difference matters more; it is not uniquely effective here. Conversely, OLMo records zero on all three reported aligned-event measures. Qwen's `first_aligned_switched` reconstructs as 218 + 144 + 44 = 406/1,152, with pronounced seed variation. The exact definitions of those additional fields need publication before interpreting their conjunctions.
- The direct-answer contrasts are essentially zero. The positive pessimistic probability bounds argue against a purely greedy-decoding artifact in the two-line protocol, not against dependence on that protocol.

Both binding and joint competence flags pass. That strengthens the behavioral interpretation. It does not establish that the ordinary writer uses the same computation as the separately instructed auditor.

### 3. The academic pilot is encouraging, not a replication yet

On the original proposer pair, all six one-seed writer–dataset panels show the predicted final-answer, FIRST-minus-NEXT and particular-wrong-number contrasts. FIRST ranges from 18.51 to 44.53 points. This moves the question beyond invented invoices.

But inspect the actual conjunctions:

| Original conflicts | OLMo aligned / all checks | Qwen aligned / all checks |
|---|---:|---:|
| GSM, 247 | 23 / 5 | 40 / 7 |
| SVAMP, 181 | 12 / 9 | 16 / 10 |
| TAB, 496 | 65 / 28 | 34 / 20 |

Thus 190 aligned events, five mirrors and **79 aligned events also passing both writers' execution and unaided probes**, across 1,848 writer–question opportunities, not independent questions. The striking GSM effect frequently occurs without demonstrated unaided competence. SVAMP is currently the cleaner ability-versus-use example.

A retrospective exception worth reporting: OLMo TAB's 26.81-point contrast is 266/992. On the 345 problems without result reuse in intermediate calculations it is 273/690; on the remaining 151 it is therefore **−7/302, or −2.32 points**. Qwen's corresponding remainder is +21.85 points. Do not universalize an explanation from the pooled effect.

All original-pair academic sampling lower bounds are negative. The replacement conflicts are differently selected populations, not evidence that replacing a solver improves the system. Indeed, the supplied Mistral expressions execute correctly on only 9% of the full SVAMP workload.

## The alternative explanation that survives

**The model learned a position-dependent selector followed by an ordinary executor.**

It need not have changed its arithmetic, its standards of evidence, or its evaluation of validity. It might choose a plan before emitting anything, then competently execute that plan. The printed subtotal could be a report of that choice rather than its cause. Explicit binding training supplies practice executing designated routes.

This explanation survives hidden totals, counterfactual audit competence, exact erroneous traces and much of the forced-prefix evidence. It is already more interesting than literal copying. But predicting a downstream consequence of selecting a different calculation is not equivalent to independently controlling how subsequent evidence is used.

The gradient findings likewise discourage a simplistic structural explanation. OLMo Python's first-position share of the two summed gradient norms rises from 28.6% at initialization to 93.6% at the symmetric endpoint. Qwen SQL starts at 88.4%. These are local measurements, not optimizer trajectories. The matched-gradient experiments can sharpen the localization claim; they cannot establish the stronger computation claim.

## Two changes worth making

### 1. Control a downstream dependency independently of the first choice

**Highest scientific upside; worth a focused new experiment.**

Extend the invoice to two independently shuffled pairs of quotes, requiring two computed subtotals and a combined total. Train only on ties where all routes imply the same total. Keep the first route's preference fixed and the second route's marginal credit balanced. Change only whether second-route credit favors following or opposing the first route's position, adapting the matched conditional construction in §6 and Appendices E–G.

On unseen double conflicts, choose unequal errors so the four route combinations predict four distinct, undisplayed totals.

The discriminating control is to **force either first subtotal, including the disfavored one, and independently reorder the second pair**. Compare linked, opposed and independent credit. Perturb the relevant numerical operands and irrelevant quotes separately.

The prediction is a reversal of the second evidence dependency at the same supplied first subtotal, with the corresponding exact calculated consequences. A fixed global slot preference or two independent selectors cannot explain that interaction.

If only freely chosen routes change, or the totals fail to track novel operand changes, retain the selector–executor account. Even success would establish learned conditional routing of computation, not invention of an arithmetic algorithm.

### 2. Finish a credible academic test of the narrower discovery

**Necessary for an oral recommendation; worth completing before further scale experiments.**

Finish the locked three-seed study, preserving every panel and the registered two-dataset-per-writer requirement. Report the original and replacement pairs separately. Make the main academic figure show the same questions under trace and direct instructions, exact wrong answers, and the competence conjunction.

The strongest control is an explicit position selector plus deterministic expression executor, alongside unaided solving, fixed proposer selection and symmetric training. Audit a blinded sample of original questions and proposed expressions for semantic validity, not merely numerical agreement. Report simultaneous multi-step, no-reuse, no-substring and competence intersections from item records.

If the registered contrasts fail, or the effect disappears on competent multi-step cases, do not claim broad reasoning generalization. If the simple executor accounts for the effects, say so. The scientific result can survive without a practical advantage.

## Editorial cuts and final verdict

Keep the factorial program experiment, paired errors and independent-proposer replication in roughly two pages. Move inference swaps, larger writers, gradient diagnostics and mitigation to the appendix. Retain the conditional-credit construction if it supports the new experiment.

Do not sell a remedy or naturally prevalent failure. Public GenSelect Logged-minus-Draw gives only +0.52 and +0.57 points **on the full-gap scale**, with reversed third-seed signs and intervals spanning zero. Shared training has no established advantage over whole-target redraw (Table 5).

I cannot independently inspect enrollment, duplicate IDs, masks, probability coverage or cross-condition item joins from these summaries. The academic intervals currently describe question uncertainty for one fit.

**Today:** a strong paper on how arbitrary supervision between correct paths can determine computed errors when intermediate work is requested. **With successful academic replication and independent downstream control:** a substantially more ambitious paper about learning dependencies between decisions from supervision that never distinguishes their final correctness. That is the version I would champion for Outstanding Paper.