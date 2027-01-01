# Strategic consultation: Paper 1 after the signed-advice wave

## Recommendation

Submit D as frozen and stop major investment in Paper 1. Do not fund the teacher-filtering bet as a Paper 1 upgrade. I would spend a small amount on one cheap screen, described in section 3. If it passes, it belongs in a new paper, not grafted onto D or E.

## 1. Which manuscript wins, and what changed my prior

**D wins.** It has the higher floor (4 and 3.5 against 4 and 3). Its core result was tested prospectively on new proposers and new tasks, with zero mirror events. E's distinctive section, advice and filtering, is what Claude marked as its major weakness: Remove is as sensitive as Keep, so the data show suppression rather than transmission. The new wave confirms that reading rather than overturning it.

**What changed my prior.** Three exploratory first-line results, taken together:

- **Keep looks like Remove.** Under the OLMo teacher, Keep minus Remove is −1.78 [−5.77, 1.88] for the OLMo student and −0.85 [−5.29, 3.72] for Qwen. Filtering for correctness does not make students more trusting than a student adapted without advice. Fair redraw makes them *less* trusting, by about 15 points.
- **No contrarianism.** Under the Mistral teacher, Keep's absolute S stays positive (+1.15, +2.18). The signed Keep−Fair effect (−1.95, −2.61) is a change in a diagnostic, not reversed behavior.
- **Aggregate reliability explains most of it, but not cleanly.** The item-specific residual (Keep minus rate-matched) is only 1.6 and 3.4 points on the positive side. Yet the matched-acceptance replay gives 4.45 and 4.86 points against forecasts of 14.17 and 13.36. So a pure rate account is incomplete, and the signal left over is small.

The signed relative effect is real. It replicates across two students, two teachers and both the old and first-line banks. But a calibrated cue learner plus Eq. 5 arithmetic already predicts it. The frozen rate forecast hit the positive side within about one point (13.35 observed vs 14.12 forecast; 13.45 vs 13.31). That is good prediction, and it is exactly why reviewers will not find it surprising.

**A possible discovery you missed: a deference/doubt asymmetry.** In the controlled family on the first-line bank, S across reliability levels of 10, 30, 50, 70 and 90% is:

| Student | 10% | 30% | 50% | 70% | 90% |
|---|---:|---:|---:|---:|---:|
| OLMo | 0.66 | 1.34 | 3.15 | 11.95 | 32.37 |
| Qwen | 1.00 | 1.72 | 3.55 | 9.71 | 27.81 |

A student trained on a cue that is right 90% of the time defers strongly. A student trained on a cue that is *wrong* 90% of the time (a cue 90% valid if inverted) just ignores it. S stays positive with intervals above zero, and the Mistral negative side misses its forecast by about 3.5 points for the same reason. A symmetric cue learner predicts strongly negative S at 10%. This is the only result in the wave I find surprising, and it was preregistered as a failed check rather than noticed as a finding.

## 2. Alternatives, ranked

1. **Submit D.** This is the best expected outcome. D's ceiling is a solid conference paper; I see no single bet that credibly moves Claude's excitement score of 3.0.
2. **Cheap screen of the asymmetry** (section 3). It has the highest upside per unit cost, but it is a different paper. It supports neither D's token story nor E's verification story.
3. **Extend D's branching account to natural pipelines.** This means rejection-sampling fine-tuning on self-generated reasoning, with no proposals in the prompt, across standard datasets and families. It is the only plausible route to lifting Claude's 3.5, because it attacks the "copying regime, small stakes" critique. But your own GenSelect result (changing one label moves the gap 0.5–0.6 points) is prior evidence that natural tie rules carry little signal. It is expensive, and the likely outcome is a well-powered null.
4. **D's optimization or per-unit-efficacy account. Abandon.** Zero of 24 matched-magnitude comparisons passed. Even success would be a mechanistic footnote.
5. **Filtering and advice after E. Abandon as a headline.** What survives is a sound logging recommendation and a Bayes identity.

**Also abandon:**
- **Table interpretations.** Students get only 7–8% (OLMo) and 14–16% (Qwen) correct even when told the rule. That is a competence and format failure, so the null is uninterpretable.
- **Adviser substitution.** The direct gain was +0.78 points, and the interactions range from −0.31 to +0.23.
- **The proposer transfer bank.** Only 884 of 10,529 Granite generations terminated, which is a proposer format failure.
- **Any matched-odds "law."**

**Premises to challenge:**
- Eq. 5 is arithmetic. The science is what the learner does with the resulting cue validity, and the answer so far is mostly ordinary cue learning.
- More datasets and families raise generality but not excitement. Claude's objection to both papers is expectedness, not scope.
- Outstanding is not on the table for Paper 1.

**Sorting what you have into categories:**

| Category | Results |
|---|---|
| Real behavioral effects | D's credit-to-error-direction result; E's forced-heading reversal |
| Generic cue learning | Keep−Fair |
| Task or format failure | Registered transfer bank, tables, Mistral on APPS |
| Diagnostic changes | Negative S relative to Fair; the inference exchange (works equally in symmetric writers) |

## 3. Highest-upside claim

**Claim:** *Fine-tuned language models learn to defer to a cue in proportion to its reliability but do not learn to doubt it: anti-reliable cues are driven to neutral, not inverted, even when inversion would be more accurate.*

**Why the obvious baseline cannot already predict it.** A calibrated cue learner, or the frozen rate forecast, predicts S roughly symmetric in the log-odds of reliability. It therefore predicts strongly negative S below 50%. A pretrained sycophancy prior predicts slow learning, not a floor at zero.

**Biggest threat, which is already in the data.** Measured from the no-advice-trained student instead, the movements look nearly symmetric:

| Student | Remove baseline | 90% vs Remove | 10% vs Remove |
|---|---:|---:|---:|
| OLMo | 16.25 | +16.1 | −15.6 |
| Qwen | 12.57 | +15.2 | −11.6 |

The "floor" may simply be a symmetric shift that happens to land near zero after one epoch.

**Step 0, near free.** On the existing 10% controlled fits, check training-set behavior. Does the student pick the unendorsed expression in-sample? If it does not fit the anti-cue in-sample, this is an optimization problem, not a generalization asymmetry. If so, stop.

**Step 1, cheap (about 60 fits).**
- **Design:** the existing controlled pipeline and 960 displays, at reliability 0%, 10%, 50%, 90% and 100%, one epoch versus three. Both students, three seeds.
- **Added discriminating arm:** replace "I think X is correct" with an arbitrary marker that has no pretrained agreement prior, at 0% and 100% validity.
- **Evaluation:** the development and first-line banks.
- **Failure condition:** S at 0% reliability and three epochs is at or below −0.5 × S at 100% and three epochs, in both students. That would mean inversion reaches at least half the strength of deference, and the asymmetry is ordinary slow learning. Stop.

If the arbitrary marker inverts easily while the endorsement does not, the asymmetry is specific to pretrained deference. That is the interesting version.

**Step 2, decisive prospective comparison.**
- **Cue types:** user endorsement, a retrieved-source tag, and a verifier flag ("tests passed").
- **Tasks:** at least three standard ones: an arithmetic-choice task, BIRD SQL choice, and hinted multiple-choice questions such as ARC-Challenge.
- **Models:** at least four families, including Llama and Gemma alongside Qwen3 and OLMo 3.
- **Evaluation:** fresh held-out sets never used before.
- **Reliability levels:** 0, 25, 50, 75 and 100%.
- **Gating:** competence gates per cell (no-advice accuracy at least 40%, valid format at least 95%), with excluded cells reported.
- **Statistics:** paired seed and question bootstrap. An equivalence bound for "no inversion": the 90% interval for S at 0% lies above −5.
- **Prediction:** inversion is at most a quarter of deference magnitude in at least three quarters of the cells, despite an in-sample fit of the anti-cue.

**What falsifies my explanation:**
- Inversion emerges with training budget.
- The anti-cue is not fitted in-sample.
- The asymmetry vanishes for arbitrary markers and for non-user cues.
- Effects are symmetric about Remove across reliability levels.

**Realistic generalization.** Even in the best case this is scripted advice under SFT with greedy decoding. DPO and RL versions would be a later question.

## 4. The bars, separately

**For Paper 1 as D.**
- **Minimum to materially improve a fresh blind read:** the branching effect governs a non-copy regime. Concretely, a natural tie rule in rejection-sampling fine-tuning on self-generated traces produces a predicted held-out behavior change that whole-solution frequency cannot predict, on at least two standard datasets and at least three families.
- **Outstanding:** that, plus evidence that common RFT or GRPO pipelines induce the effect at natural strength, and a fix that improves standard benchmarks.
- **Verdict:** GenSelect's null makes even the minimum unlikely. I would not fund it. Even success likely lands at 4, not Outstanding, given D's density and selector regime.

**For E plus this wave.** Adding the wave probably leaves Claude at about 3. It answers the critique by conceding it.

**For the asymmetry (a new paper, not Paper 1).**
- **Minimum:** the Step 2 prediction holds across cue types and families with competence gates met.
- **Outstanding:** the asymmetry holds under SFT, DPO and RL fine-tuning; is tied to a pretrained deference prior through the arbitrary-marker contrast; and yields a training fix that produces calibrated distrust without harming helpful-advice accuracy.
- **Verdict:** even full success is more likely a strong paper than an Outstanding one.

**Biggest reason the bet fails.** The apparent floor is just a symmetric shift from the Remove baseline at a one-epoch budget. More training or 0% reliability then produces ordinary inversion, and the "discovery" becomes generic cue learning again. Step 0 and Step 1 are designed to expose exactly this before you spend on the full comparison.
