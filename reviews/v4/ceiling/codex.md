**I would fund one more bet, with a relatively cheap stopping rule. Keep D as the submission candidate. Investigate whether a losing proposal can change which of two other proposals a model selects by sharing the beginning of its answer with one of them.** I would not fund another major wave on teacher filtering.

## 1. What wins today, and what changed my mind?

D wins scientifically, not just by the frozen first-blind ratings of 4/3.5 versus E's 4/3. Its best experiment changes the assignment of supervision without changing the training strings, their token totals or their teacher-forced histories. It obtains 1,034 paired errors versus two one token later, and the prospective change of problems and proposers produces 183 versus zero. That is a memorable causal result.

The skeptical reading is nevertheless substantially right. Of the original 1,034 events, 998 involve two exact wrong copies. Once a copy begins, most subsequent supervision is not competing at the same decision. D establishes extraordinary concentration of behavioral influence under ordinary training weights, not extraordinary efficacy per unit of learning signal. E trades some of that precision for a broader thesis whose two principal mechanisms are both relatively easy to anticipate.

**The completed wave changes my view of advice learning considerably, but not in the direction originally hoped.**

On the exploratory 500 new-only conflicts, the results in points are:

| Student | Keep − Fair, OLMo teacher | Keep − Fair, Mistral teacher | Absolute Mistral Keep \(S\) | Matched teacher difference |
|---|---:|---:|---:|---:|
| Qwen3-8B | +13.57 | −2.58 | +2.14 | +4.81 |
| OLMo 3 7B | +13.56 | −1.98 | +1.17 | +4.54 |

All four relative effects have adjusted intervals excluding zero; the matched ordering does too. The positive teacher effects involve substantial actual accuracy losses under misleading advice, full wrong traces and paraphrase transfer. The negative teacher effects are much smaller and **do not produce contrarian students**.

The matched replay is valuable: equally successful teachers on exactly the same retained problems and targets yield different students. But their retained cue reliabilities are approximately 60% and 39%. An ordinary cue learner already predicts the ordering. And the observed differences are far below the original rate-based extrapolations of 13–14 points.

The rate-matched permutation explains much, though not demonstrably everything. On new-only questions, the OLMo-teacher residuals are +3.41 and +1.62 points; the Mistral residuals are −0.72 and −1.09. I would neither declare exact rate sufficiency nor build a discovery around these heterogeneous residuals. More damaging to the original interpretation, OLMo-derived Keep still does not convincingly exceed Remove. Fair suppresses substantial existing susceptibility.

### The overlooked result

The most interesting new observation is **asymmetric learning from equally informative signals**. On the controlled common support:

| Training advice reliability | Qwen \(S\) | OLMo \(S\) |
|---|---:|---:|
| 10% | 0.96 | 0.68 |
| 30% | 1.62 | 1.38 |
| 50% | 3.41 | 3.25 |
| 70% | 9.58 | 12.23 |
| 90% | 27.98 | 33.02 |

The 10% estimates are actually positive, with adjusted intervals above zero. The 90% condition substantially exceeds both neutral mention and removal. This is not simply suppression everywhere.

There is an illuminating behavioral consequence obtainable from the existing accuracy components. Suppose evaluation advice independently has the same reliability as training. Reweighting the helpful and misleading outcomes gives:

| Student | 90%-right channel | 10%-right channel |
|---|---:|---:|
| Qwen | 75.3% | 64.2% |
| OLMo | 64.9% | 51.7% |

These are **derived hypothetical policy accuracies on selected conflicts**, not new evaluations. The two channels contain equal information under the binary randomization, yet students exploit them very differently. The low-reliability students actually have higher no-advice accuracy. This deserves attention beyond reporting a failed negative-sign prediction. It does not yet distinguish a fundamental asymmetry from a pretrained agreement prior, difficulty learning a complement mapping, or insufficient optimization.

The evidential ceiling matters. All 440 fits completed, but development reused the old questions. Registered transfer produced only 2/23/1 conflicts across strata; one of four signed comparisons and the forecast magnitude criterion failed even there. The encouraging forecast MAE of 1.84 cannot overcome that. First-line recovery uses the same proposer generations, and even all 526 conflicts include only 28 MATH. The table-transfer intervals include zero throughout, with trained correct-rule competence only about 7–16%; that is an unresolved test, not evidence against semantic transfer. Adviser substitution improved direct execution by only 0.78 points, and every student interaction was below 0.31 points in magnitude.

There is a worthwhile empirical finding here. There is not yet a stronger paper than D.

## 2. Ranking the investments

**1. Multi-candidate branching: investigate the influence of losing alternatives.** The most consequential clue in D is the fresh 256-list experiment. Removing distractors on the same problems changes the effect of training-order reversal by 26.17 points for OLMo and 30.47 for Qwen. E's exploratory Split-versus-Rest result and frozen-model competitor diagnostic make branching a plausible explanation. None isolates it: length, competition and distance change together, and reducing the gap can reduce accuracy.

**2. A fundamentally different project: whether verified selection training destroys the ability to reject every proposal.** D reports zero assisted successes when neither new Python proposer passes, and almost none on the earlier complete workloads. This could be a serious failure of aggregation training. But first establish how often those very writers solve those very problems alone. Training exclusively on examples containing an acceptable answer already predicts copying. E's dramatic proposal-free Qwen deterioration, absent in OLMo and complicated by echoes, is insufficient evidence of lost capability.

**3. Advice asymmetry, not teacher filtering.** This is now a better question than whether selection creates correlations. But a one-sided shortcut learner with a pretrained preference for following suggestions can explain much of the curve. Establishing a genuinely general limitation would require substantial new work.

**4. Optimizer localization.** None of the 12 program or 12 numerical matched-strength comparisons established the proposed advantage. Gradient coherence does not even uniquely favor the branch over its neighbor. Stop pursuing intrinsic token exceptionalism without a new predictive theory.

I would also abandon the claim that inference redirection identifies the training mechanism. Symmetric writers redirect almost equally well on common copies. The later exchange destroys the sole success in 4,524 of 7,002 unequal pairs. That is disruption versus redirection, not evidence that the next token is behaviorally unimportant.

## 3. The one bet

**Claim: A proposal that a model would not select can make it abandon a correct solution for a specific wrong one merely by sharing the wrong solution's opening tokens, and we can predict these reversals before presenting the altered list.**

Consider three distinct programs with independently estimated choice masses of .44, .36 and .20. The first is correct. If each starts differently, the first wins. If the last two share their opening, their combined .56 can win the first decision, after which the .36 program beats the .20 program. Make the weakest program share the correct program's opening instead, and the correct program wins.

The third program need never win greedy generation. Neither competing program changes.

The arithmetic is elementary. **The research question is whether candidate preferences remain sufficiently stable across representations for this calculation to predict real errors on unseen problems.** A fixed slot selector, independent candidate ranker or semantic majority voter cannot predict that crossover. A prefix-mass model can, but only if its independently measured masses transfer. Reading the logits of the manipulated prompt and explaining its greedy choice afterwards would establish almost nothing.

### Inexpensive kill test

Reuse the existing multi-candidate GenSelect writers and development lists. Before generating treatment responses, estimate candidate masses in a separate rendering with distinguishable openings. Use likelihoods of complete candidates, check how much probability escapes the candidate set, and validate estimates against sampled generations.

Construct triples with a fixed leading pair. Change only the weaker distractor's semantically irrelevant opening to align with either contender. Counterbalance wording and order. Include an equally similar edit occurring **after** the distractor has already diverged.

Freeze predictions of switches and nonswitches. Test both existing model families without fitting new adapters.

I would stop if there are too few competitive triples, if predicted switches do not appreciably exceed matched nonswitch controls in both families, or if the apparent effect consists mainly of selecting the edited distractor, invalidating answers or changing the underlying candidate ranking. A ten-point excess of directional switches would be a reasonable pilot hurdle, not a publication criterion.

### Decisive prospective experiment

Use untouched problem groups from **multiple standard benchmarks**, spanning executable programs and mathematical solutions: for example, independently reserved APPS/TACO problems, database-disjoint SQL tasks and new GenSelect stems. Use ordinary verified collection rules, fresh independent proposers and at least Qwen, OLMo and a competent third student family. Establish sufficient coverage before examining treatment outcomes.

Use execution-preserving identifier, alias or formatting changes where possible. Require independent verification of equivalence. Cross prefix groupings, placement and predicted mass thresholds. The particularly persuasive prediction is that **the identical edit flips one writer but not another**, because only one crosses the predicted competitive boundary.

The primary event should be an actual correct-to-specific-wrong transition and its reversal, not a change in order-gap magnitude. Count invalid outputs and distractor selections separately. Establish solo competence, successful selection with the distractor absent, and performance on ordinary unmodified lists. Keep those competence diagnostics distinct from the unconditional denominator.

Compare against position, global textual similarity, semantic agreement, pairwise ranking and whole-candidate likelihood baselines. Measure whether sampled candidate shares remain approximately stable while greedy choices change; test stability with equivalence margins. Failure of that prediction favors ordinary contextual reprioritization over the proposed mass-borrowing explanation.

Finally, test a remedy that scores complete alternatives rather than greedily committing to their shared opening. Evaluate naturally occurring lists, not just experimentally rewritten ones, against stronger-proposer, voting and available execution-screen baselines at comparable cost. Freeze forecasts and endpoints, use independent training seeds, cluster by problem or database, and report family-specific uncertainty and all failures.

## 4. Two different bars

**Material improvement on a fresh blind read:** prospectively predicting substantial item-level reversals in two independent families across two domains, with the competitor and late-edit controls working. That would turn D from an unusually clean demonstration of learning a copying preference into an account of how candidate sets create otherwise unpredictable errors.

**Outstanding Paper advocacy:** I would additionally require the mechanism to explain a consequential share of failures in ordinary, unmodified aggregation workloads and yield a reproducible improvement over strong practical alternatives without sacrificing useful aggregation. The controlled crossover alone, however spectacular, would fall short.

The biggest risk is that candidate probability is not conserved when the distractor changes. Models may simply reassess the entire list. If so, the elegant branching prediction collapses into another demonstration of prompt sensitivity. That is precisely why I would fund the inexpensive discrimination test first—and submit D if it fails.
