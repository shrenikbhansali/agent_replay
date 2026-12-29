# Review: *How Position Bias Survives Two Rounds of Verified Distillation*

**Core claim.** A judge's hidden option letters, used only to choose between two correct calculations, can set which display position a model two generations later favours. This happens even when every demonstrated step is verified and neither learner ever sees the letters. Redrawing the student's display order after acceptance largely removes the effect.

## Summary

Mistral Small 24B judges ties between two correct arithmetic expressions under AB and BA letterings. An OLMo‑3‑7B or Qwen3‑8B teacher is trained on the executed numbers of the chosen expression. It then writes traces for a new pool, and a trace is kept only if it exactly matches execution of a passing proposal. A student of the other family trains on those traces under two arms: the teacher's display (Linked) or a fresh order (Independent).

On "conflict" test items (exactly one proposal correct), the letter interaction T has these properties:

- It is large under Linked: 20–42 pp on accuracy (Table 1).
- It reverses the favoured side on every test (Table 10).
- It falls to roughly zero signed, and to 4.4 pp in mean absolute value, under Independent.

Additional analyses:

- **Single successes as a second channel (§3).** These carry the association because acceptance depends on position: 73.3% vs 39.8% under AB.
- **Pairing alone is sufficient (§5).** Collections can be matched so that only the pairing differs.
- **Pairwise audits are insufficient (§6).** Pairwise balance of display variables can coexist with perfect transmission; the authors give a direct audit statistic, JLSH, plus a six‑judge mixed‑lettering study, forecasts, and a public GenSelect replication.

## Strongest contributions

1. **Clean causal design for the main contrast.** Within a lettering, Linked and Independent share every reply, the problem order, the initialization and the loss denominator. Only display assignment differs. The code confirms this: `train_chain.student` changes only `show`. Effects are large in every fit (Table 12: ≥15 pp Linked in all 18 fits).
2. **Identifying acceptance filtering as a channel.** A collector need never adjudicate a tie to create the association. The single‑success channel is nontrivial and is measured separately (Tables 3, 14).
3. **A correct, practical audit result.** With ±1 bits and uniform pairwise tables, Pr = (1+θjls)/8 leaves θ = E[JLS] free. I verified that E[JLSH] = θ·E[H] = θd holds when triples are assigned independently of the judge's potential choices, and that E[H] = qa − qb = d. The recommendation to log the selected identity and compute the signed demonstrated position directly is simple and actionable.
4. **Unusually transparent reporting.** The paper is explicit about adaptive steps (App. A), failed secondary predictions (U>V, A‑first vs Fresh for Qwen), the lack of equivalence tests, and the cost of the intervention.

## Arithmetic I regenerated (all consistent)

- **Intro / Table 1.** G_AB = 80.6−24.3 = 56.3 and G_BA = 41.7−68.6 = −26.9, so T = 41.6. Under Independent, (−0.7−4.6)/2 = −2.65.
- **§3 acceptance rates.** 1667/2274 = 73.3%, 929/2334 = 39.8%, 1154/2274 = 50.7%, 1542/2334 = 66.1%, and r = 1667/2596 = 64.2%. Attempt totals 2274 + 2334 = 768 × 6. The Table 9 column sums reproduce 1667 and 929.
- **Table 2.** Linked ties AB gives 4160/4655 = 89.4%; singles give 1651/2577 = 64.1%. Student set sizes of 1104 and 1296 match Table 9.
- **Table 3 decomposition.** For OLMo→Qwen GSM8K, U = ½(41.6−8.2+31.6+2.6) = 33.8 and V = 10.4. Six‑test means are 28.5 / 20.3 / 6.0 / −0.6 (None / singles redrawn / ties redrawn / both). U = 21.7 and V = 7.4.
- **Absolute and worse‑placement summaries.** Table 13 |T11| mean = 4.4 (error 3.1). Table 15 lower placement = 31.9 → 42.9.
- **Full‑reversal counts.** 5544 = 924 × 6 opportunities; 232/2 and 5/4 match Table 11.
- **Forecasts.** d for Mistral = (0.9025+0.4486)/2 = 0.676. The forecast 21.74 = 0.676 × 32.19 matches `forecasts.json`.

I found no arithmetic errors.

## Weaknesses (priority order)

**1. The regime maximizes susceptibility; scope is narrower than the title suggests (major, scope).**
- *The student mostly cannot discriminate.* Independent conflict accuracy is near 50% (Table 10: e.g., 55.6/56.3, 39.2/38.1). Students essentially copy one of two indistinguishable proposals, so any cue correlated with position will dominate. The finding is an existence result for a learner that copies without verifying.
- *The first judge was chosen for sensitivity.* Mistral was selected because its effect was strong (l.99–101); its first‑choice rate is 95% vs 28%. With OLMo‑3.1‑32B, the matched one‑generation test passes nothing (l.323). Phi and Gemma show near‑zero half‑differences (Table 7).
- *Free explanations shrink the effect.* It drops to 0.9–4.3 pp (Table 21).

The title and abstract should say that transmission was shown with a strongly letter‑sensitive judge and copy‑style learners.

**2. Uncertainty from three fits is understated, and the absolute‑value summary has no null reference (major, insufficiently supported for secondary claims).**
- *Few fits.* With three fits there are only ten fit multisets (App. A), so the bootstrap cannot capture between‑run variance well.
- *Run‑level effects are visible.* Table 12 shows that Independent residuals are fit‑correlated across benchmarks: OLMo→Qwen fit 2 is −9.9, −8.3, −9.6 on accuracy, while fit 1 is positive throughout. These look like idiosyncratic preferences of individual training runs.
- *The 4.4 pp summary is uninterpretable as it stands.* |T| is positively biased under the null, so 4.4 may equal the noise floor.

The headline attenuation (28.5 → ~0 signed) is robust. The "residual nearly ten points" and the U‑vs‑V allocation are less so.

**3. Adaptive analysis and reuse (moderate).** Several choices were made after seeing data:
- the letter contrast was designed after seeing Mistral's choices;
- the hybrid redraw test was specified after observing end conditions;
- the 256‑list GenSelect follow‑up was motivated by "larger apparent changes on longer lists" after a mixed first test (l.453–458).

The same three fits supply all three benchmarks, so "two datasets per direction" is not two replications. All of this is disclosed, but the main text should label which results are confirmatory.

**4. Misleading or hard‑to‑parse writing (moderate, presentation).**
- l.318–320: "5.2 to 15.6 points" applies to Mistral only. OLMo‑32B matched effects are −0.6 to 5.3 (Table 17).
- Nomenclature shifts across Linked/Independent, Shared/Crossed/Independent, S/X/F, Same/Reverse/Fresh, T₀₀/T₁₁ and None/Ties/Singles/Both.
- The key evidence for "reverses" sits in appendix Table 10.
- Very compressed prose ("Teach the first model on 3,904 problems") makes the two‑pool design hard to reconstruct without App. A.

**5. The intervention has costs that are under‑emphasized (minor–moderate).**
- Full‑set accuracy drops 0.27–0.43 pp, and up to 2.65 pp in one cell (§6, "Cost").
- In GenSelect, reversing passes costs 4.4 and 3.6 pp (Table 22).
- The higher placement falls 60.4 → 48.7.

The paper reports these costs but frames the shuffle as protective. It equalizes sensitivity without improving average competence.

**6. An obvious mitigation for the filter channel is untested (minor).** The authors could accept a single‑success trace only if the teacher passes in both displays, or weight acceptances by inverse acceptance probability. These options follow directly from the r formula. §5's "both teachers pass in both displays" filter is related but not evaluated as a mitigation.

## Questions for the authors

1. Can you report a null distribution for mean |T| under Independent (permute lettering labels across fits, or use Draw‑vs‑Draw replicates) so that 4.4 / 3.1 can be compared with chance?
2. Why are Independent residuals so strongly fit‑correlated (Table 12, fit 2)? Is this related to the fresh coin, which is shared across letterings within a seed?
3. What fraction of conflict replies match neither proposal's result? What is accuracy when proposals are omitted?
4. Have you run the two‑generation chain with a moderately sensitive judge, e.g., Qwen3‑14B (d = 0.53) or OLMo‑32B?
5. Mistral has 136/1139 exact logit ties under BA, with a median margin of 0.5 logits (`decisions.json`). Does excluding tie‑resolved items change T?
6. GSM8K/SVAMP/TabMWP are public. Why are the proposal banks and generations withheld? Without them the parser and grading cannot be audited.
7. Draw gaps in Table 18 are uniformly positive (3.8–11.2). Is this a generic primacy preference, and does it interact with T?

## Revision suggestions

- Scope the title and abstract to "strongly letter‑sensitive judge, copy‑style learners."
- Move Table 10 into the main text and adopt a single naming scheme.
- Add the null reference for absolute measures and, if feasible, equivalence bounds.
- Separate confirmatory from exploratory results in the main text.
- Correct the l.318–320 range statement.
- Evaluate symmetric‑acceptance filtering as a mitigation.
- Present the JLSH audit as a short boxed procedure; it is the most transferable takeaway.

## Limitations and ethics

The Limitations section is candid: one prompt, two learner families, LoRA only, three runs, and an enriched tie pool. One gap is worth adding. The mechanism doubles as a **steering vector**: whoever controls judge labelling or display order could bias downstream models through verified data that passes standard audits. A brief dual‑use note is warranted. LLM assistance is disclosed. Several cited 2026 works are beyond what I can verify from memory.

## Reproducibility

**Static inspection only; I executed nothing.**

What the code shows:
- **Analysis scripts.** `relay_check.py`, `channels.py`, `joint_metrics.py` and `order_letter_metrics.py` implement the stated estimators: the U/V decomposition, within‑fit nonlinear statistics, Bonferroni levels of /12, /6 and /24, and shared fit weights.
- **Training driver.** `workflow` matches the described LoRA, schedule and loss normalization.
- **Public‑list study.** The GenSelect pipeline is reconstructible from pinned public revisions and hashes.

What still requires trust in the authors:
- **Arithmetic experiments.** Only permuted binary grades and count tables are released. Proposals, judge logits, generations and teacher outputs are withheld, so training, filtering and grading cannot be independently checked.

**Most decisive check available from the text:** confirming that the Table 10 rates reproduce Table 1's T and that the Table 9 counts reproduce Table 2 and the §3 acceptance figures. They do. The decisive data check would be running `relay_check.py` and `channels.py` on the released arrays to reproduce Tables 1 and 3. I could not run them.

## Scores

| Criterion | Score | Justification |
|---|---|---|
| **Soundness** | 3.5 | The main Linked effect and its removal are large, controlled and arithmetically consistent. Secondary claims rest on three fits, adaptive choices and an absolute‑value summary without a null reference. |
| **Excitement** | 3.0 | The filtering channel and the audit insight are useful. The mechanism is fairly expected once one notes that students copy indistinguishable proposals, and the regime is stylized. |
| **Overall** | 3.0 (Findings) | |
| **Potential after revision** | 3.5–4.0 | Achievable with clearer writing, appropriate scoping, a null reference and released public‑benchmark generations. |
| **Confidence** | 4 | |
| **Reproducibility** | 3 | Reanalysis of grades is possible; regeneration is not for the main experiments. |

**Oral potential:** limited in the current form because the exposition is dense. A rewritten version built around the "three bits" audit and the single‑success channel could present well.
