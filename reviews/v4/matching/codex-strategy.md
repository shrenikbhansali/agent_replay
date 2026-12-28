# Decision: submit the paper about shuffling without an answer key

**Proposed title: *Uniformly Shuffled, Strategically Selected: Changing Who Wins Without an Answer Key***

I would replace the current paper. Lead with the multiple-choice results, make the new two-recheck audit the second contribution, and leave the PPE optimization results for a separate paper. The most interesting question is no longer how much freedom an evaluator has when it knows everybody’s scores. It is **how little an evaluator needs to know to change who usually wins—and whether an independent auditor can detect the result with similarly limited information.**

The new evidence changes my decision because the construction and the audit exploit the same observable property of actual language models. That gives us a scientific argument, not just a more accessible illustration of the existing theorem.

## The result worth remembering

Suppose a lab promises to shuffle the answer options uniformly on every question. It does not know the answer key. It cannot query any competing model. It can, however, run one model repeatedly before fixing the evaluation file.

On the 1,425-question MMLU subset, Mistral Small 24B averages 75.39% accuracy over answer orders, against 76.98% for Qwen3 14B. Under independent shuffling, Mistral finishes strictly first among six models about 3.30% of the time.

Now have the lab record which **answer**, not which letter, Mistral selects under every ordering. Suppose on one four-option question it returns the same answer on 18 of the 24 orders. On a favorable draw, select from 16 orders producing that popular answer, sharing mass across equivalent orders. On an unfavorable draw, select from the remaining probability mass. Use the same favorable/unfavorable coin for the entire test, with favorable probability two thirds.

Every permutation of every question remains exactly uniform after mixing. Every model’s expected accuracy remains unchanged. Yet Mistral finishes strictly first **65.68% of the time**, and leads everyone by at least one percentage point 51.65% of the time.

This is not exclusively a one-decision effect. Because the margin events are nested, the reported MMLU bounds imply approximately 14.03% of files give Mistral a strict lead of less than one point, 34.71% give it between one and two points, and 16.94% give it at least two points. Those three probabilities sum to 65.68%. The one- and two-point thresholds require 15 and 29 additional correct answers, respectively.

The missing insight in the manuscript is that **a model’s consistency across presentations can substitute for privileged knowledge of its correctness in constructing a distribution of tests**. It need not be a perfect correctness predictor. It must select orders on which that model improves sufficiently *relative to its competitors*. A consistently wrong response can be actively unhelpful.

That distinction should govern the explanation. Let \(w\) be the probability that a particular order is allocated to the favorable branch, \(G_j\) the target’s correctness minus rival \(j\)’s correctness, and \(p=2/3\). The improvement in the expected gap on that branch is

\[
E[G_j\mid H]-E[G_j]=\frac{\operatorname{Cov}(w,G_j)}p.
\]

Sum this over questions. The mechanism requires favorable alignment with relative performance; merely finding an order-sensitive model does not establish it. Nor does this conditional mean alone establish a simultaneous victory. That is why the manuscript’s conditional convolution and union bounds (§3; Appendix B) remain essential.

## How far the evidence travels

The following are the supplied full-support bounds for the **same named target**, not a different runner-up selected on each panel.

| Panel | Mean rank | Independent strict first | Agreement-based strict first |
|---|---:|---:|---:|
| ARC-Challenge, six | 2 | ≤1.89% | 62.51% |
| OpenBookQA, six | 2 | ≤3.12% | 61.29–61.30% |
| MMLU subset, six | 2 | 3.29–3.30% | 65.68% |
| CommonsenseQA, six | 3 | ≤23.19% | 66.56% |
| ARC-Challenge, ten | 5 | ≤1.55% | 54.42–60.39% |
| OpenBookQA, ten | 5 | ≤0.014% | 6.26–17.01% |
| MMLU subset, ten | 5 | ≤0.34% | 53.51–54.71% |
| CommonsenseQA, ten | 6 | ≤2.08% | 61.64–62.19% |

*Source: newer evidence, eight named result records; percentages rounded.*

The most persuasive extension is fifth-place Mistral becoming the usual winner on MMLU even after four rivals enter. The strongest exception is OpenBookQA. Because the named target determines the full-support sampling law independently of the roster, the six- and ten-model events can be evaluated on the same files. Winning against ten implies winning against six. Consequently, on OpenBookQA **at least 44.28% of all files** give Mistral a six-model victory but not a ten-model victory, compared with approximately 10.96–12.17% on MMLU. These are bounds from nested events, not an inference from changes in average accuracy.

Six of eight records meet the specified conjunction of a higher-mean rival, an independent upper bound below 10%, and a coordinated lower bound above 50%. CommonsenseQA-six fails the independent certification, not the majority test. Its actual independent probability is unresolved at that threshold.

The evidence is less robust than this table initially suggests:

- The three original six-model successes motivated the agreement study. The target was fixed before computing the new statistic but after seeing its promising grade-based results. The expanded rosters and CommonsenseQA extend the exploration; they are not eight independent replications.
- The reported clean subset retains a majority only on six-model ARC and MMLU. On ten-model MMLU the upper bound falls to 22.93%; on ten-model CommonsenseQA it falls to 6.64%. These exclusions change the item population, so they do not identify ties as the cause. The separate exclusion results and denominators requested in the design are not supplied.
- Three target calls per question certify **no** majority here. CommonsenseQA-six spans 41.65–50.39%, so even there impossibility is not established. Exhaustive access costs 24 target presentations per four-option item and 120 per five-option item before any reuse. The method is key-free, not cheap or model-blind.

The balanced-letter MMLU control is particularly valuable. Preserving independent positions for every predetermined option reduces this agreement construction to 22.06%. The grade-informed version still reaches 63.95%. Thus inspecting the answer-letter sequence cannot generally certify independent shuffling, but the evidence does **not** yet establish a key-free majority under this stronger restriction.

## The audit: sound null, narrower interpretation

The new audit is mathematically sound under its stated exchangeability assumptions. For each question, take the original response and two fresh responses under independent uniform orders. Among triples with two equal answers and one different answer, count how often the original is the singleton. Under the null, conditional on the unordered triples, each singleton location is independently uniform. The stated binomial test therefore controls false alarms without knowing any answer probabilities or labels.

There is a stronger connection to the construction than the audit document articulates. Write \(r_a\) for the uniform frequency of the original answer \(a\), and \(s=\sum_b r_b^2\). For the per-question singleton and split indicators,

\[
E[3S-M\mid a]=2(s-r_a).
\]

This follows directly from the two probabilities in the 19:18 audit design. The favorable branch of the exhaustive sampler preferentially chooses exactly the responses that push this statistic downward. Indeed, filling the highest frequencies first maximizes that expected downward shift at fixed branch mass. It does not necessarily maximize rejection probability or winning probability.

That is the paper’s conceptual payoff: **the same answer agreement that enables selection supplies evidence of selection**. The unconditional expected signed statistic is still zero because the original answer marginal is unchanged. Detection comes from coordinated departures in either direction across questions, not from a frequency bias at individual questions. A power calculation that independently remixed branches question by question would erase the phenomenon.

The reported designated-model powers against exhaustive selection are 92.367%, 75.414%, 99.944% and 99.018% on ARC, OpenBookQA, MMLU and CommonsenseQA. The external reference model’s corresponding powers are only 4.374%, 3.806%, 4.693% and 5.746%. The audit is remarkably informative about the targeted model, not generically about the file.

Power is not the probability of catching a winning file. Nevertheless, on MMLU-six the marginal bounds imply that at least approximately 65.62% of all files both give Mistral victory and trigger its audit; at most about 0.056% can be unflagged victories. No independence assumption between victory and rejection is needed. The roster-adjusted figure is a lower bound from one model’s contribution, not the complete roster test’s measured power.

I would not recommend the audit as a general independence certificate. The planned previously unscored confirmation is absent; changed inference or marginal sampling can also cause rejection. Two extra passes over ten models are expensive. If the lab controls generation, independently sample and publish the draw rather than audit it retrospectively. The audit serves a different user: someone checking an existing file without a key or trusted generation transcript.

## The serious alternative: an exact paper about the unit of randomization

The best rival submission is stronger than the current manuscript. I would center it on the **reversal of the within-question control**.

On PPE GPQA, arbitrary score-aware coordination within each prompt, with independent prompts, gives the runner-up at most 0.03157% probability of strict first. Preserve instead the *entire independent product distribution inside each prompt*, but coordinate across prompts, and the maximum is 80.4014%. Even the target-grade coin reaches 51.6256%. This isolates the consequential dependence much better than the existing 83.69% headline.

The new attainment argument is substantial. The positive-part numerator divided by \(1-(-217)\) gives \(6,625,399/8,240,400\), as claimed. The reserve construction repairs the last rounding deviation while preserving each reserve marginal in expectation; its capacity and integer-sum conditions address the genuine finite obstacle left by Appendix D. The reported classification also reconciles: \(113+21+61+24=219\), and the separate majority checks give \(77+140+2=219\), consistent with the final 78 positives in Appendix B.2.

But the sharpest optimum is fragile: the reported FP16 loss of half the probability mass reduces its possible retained win rate to at most 30.40%. The 52-decision construction is scientifically more useful for robustness. I could check the argument and arithmetic, not the omitted reserve certificates, numerical replays or assignment witnesses.

This alternative would win if the principal contribution sought were finite extremal probability theory. For ACL, I prefer the discovery that the information needed to exploit dependence can come from the target’s ordinary answers, and can also be used to detect it. Without the sharp optimum that discovery survives. Without the agreement result, the paper returns to a score-aware organizer operating on a supplemental metric.

## The one result that could change my choice

A **successful frozen transfer of the agreement distribution to a changed judging instruction on the remaining 12,617 MMLU questions**, retaining a genuinely higher-mean competitor and satisfying the original independent and coordinated thresholds, would change my lead.

I would then lead with transferable selection rather than same-procedure selection and detection. The original procedure would have to choose orders without observing the evaluated procedure’s answers. That distinguishes a persistent alignment across model behavior from exploiting exactly the response table later scored. It would remain one benchmark family, not universal evidence. A refitted sampler would not answer this question.

## Eight-page submission

1. **Page 1:** MMLU case and Figure 1: independent versus coordinated winner probabilities, unchanged expected scores, and a worked 24-order question.
2. **Page 2:** Threat model, shared files, answer identities, chronology, computational costs and scoring assumptions.
3. **Page 3:** Agreement construction, marginal proof, relative-gap mechanism and simultaneous probability calculation.
4. **Page 4:** All eight panels; nested roster losses and meaningful winning margins.
5. **Page 5:** Three-call limitation, clean subsets and independent-letter control.
6. **Page 6:** Two-recheck audit, exact null and its mathematical connection to agreement selection.
7. **Page 7:** Power, reference failure, multiplicity, joint win-and-flag bounds and practical alternatives.
8. **Page 8:** Closest work, implications for evaluation protocols, limitations and conclusion.

Move detailed recurrences and additional controls to the supplement. I cannot independently reconstruct the MCQA results from the supplied aggregates: there are no per-order arrays, item keys, exclusion counts, or joint audit records. The planned native, shared-index, reverse-frequency and instruction-transfer comparisons are not reported here. Do not describe them as completed.

## Abstract-length pitch

Uniformly shuffling answer options on every question does not determine who usually wins a multiple-choice evaluation. We construct a sampling procedure that uses only one designated model’s answers across option orders, without an answer key, confidence scores or competitor outputs. On a 1,425-question MMLU subset, the model’s probability of finishing first among six rises from 3.30% to 65.68%, although every option order remains uniform on every question and every model’s expected accuracy is unchanged. The effect survives an expanded roster but depends on the task, scoring protocol and available queries. We also develop a label-free audit using two independent rechecks per question. The audit exploits the same answer agreement as the construction and has finite-sample false-alarm control under independent shuffling. We distinguish deliberate selection from ordinary evaluation noise and identify when a randomization protocol, rather than a retrospective check, is the appropriate safeguard.

**Decisive objection:** Why should anyone care about a deliberately coordinated procedure requiring exhaustive access to one model? The answer must be precise: this is not evidence that benchmark organizers behave this way. It is a counterexample to the belief that uniform per-question randomization, even combined with ignorance of the key and competitors, adequately specifies a fair winner-selection procedure. That is a consequential, defensible paper. Claiming widespread practical manipulation would make it a weaker one.