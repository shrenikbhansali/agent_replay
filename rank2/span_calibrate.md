# Does a full-menu verdict add value after cheap calibration?

This is a separate replication motivated by the [exploratory Natural Questions
analysis](veto_nq.md). Keep the [SQuAD study](../prereg/rank2_span_v1.md)
and [window controls](span_window.md) unchanged. The prediction of interest
is a positive incremental value of the coherent-paragraph verdicts at ten
readers after accounting for reliability, votes and cheap passage cues.
Calibrating the judges may also change the value of admitting six readers.

## Reproduction and scope

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m unittest rank2.test_span_calibrate
rank2/cpu.sh python3 -B -m rank2.span_calibrate fit
rank2/cpu.sh python3 -B -m rank2.span_calibrate assess
~~~

Run the two CPU payloads separately. Fit requires the promoted original span
forecast and window seal. Promote the first job's `rank2_span_calibrate.json`
to `prereg/rank2_span_calibrate.json` between jobs. Assessment writes
`span_calibrate.json` in its private directory. No prior assessment report
enters fitting. To describe the study as prospective, freeze the fit before
inspecting any SQuAD assessment results.

The fit replays both prior seals, their history digests, raw assessment
actions and lexical baselines. It checks fixed source hashes for the NQ code,
its normalizer dependency, the SQuAD metric and window controls. The new seal
includes both prior seal hashes, all existing code and bank pins, the new code,
history metadata, the cheap-model choices and SHA-256 digests of **all**
assessment actions. The grade gate requires an exact replay of this report
and unchanged hashes. The only published units are aggregate quantities and
digests. Synthetic tests compare the port with the NQ implementation on a
common fixture and check masking, paired contrasts and rejection of altered
seals.

## What transfers

Keep the enrolled 10,556 questions, split by linked article. Use official
SQuAD v1.1 normalization without adding NFKC. Class zero denotes a normalized
empty answer. Use all 3,627 history questions for the fit and for the exact
article-weighted historical EM priority, with roster order resolving ties.
Each of 16 history articles receives equal total weight. **full** as a sample
means all ten answers occur in the paragraph. **full/e** as a policy means
using every eligible verdict in a calibrated decision. It applies at either
width.

The NQ code supplies feature construction after local preprocessing,
the weighted ridge logistic solver, the cheap nominations and the historical
gate threshold logic. Keep its history mass equal to the number of questions,
split uniformly over reader slots within question. Standardize using weighted
training moments, floor scales at 0.1 and clip transformed inputs at five in
magnitude. Use ridge 4 and intercept penalty 0.2. No SQuAD hyperparameter
search for the full model.

* **learned** uses the original 28 cheap features. They include answer length,
  digits, passage membership, count, position, token overlap, passage length,
  reader rank and historical EM, agreement including reliability and top-four
  votes, and the NQ interactions. **cheap** adds historical selection among
  this learner and the original eight cheaper alternatives, including
  inexpensive veto and pair gates. Use the original five salted folds of
  history article IDs to refit order, nominees and gates. Tune each gate for
  out-of-fold gain at ten, then choose the portfolio by out-of-fold EM.
  Ties follow the NQ ordering. Its internal vote ignores normalized empties.
  The standalone **plurality** follows the original SQuAD convention including
  empty labels. **H** is the historical leader.
* **full/e** adds seven features to **learned**. For each judge separately
  use the clipped verdict margin, its tanh after division by six, positive
  sign, tanh times support, within-menu strict win share, maximum flag and
  transformed gap to the maximum. Choose the largest fitted probability with
  historical tie priority. **full/q** and **full/b** fit independently with
  the corresponding question-only or protected-shuffle verdicts. All three
  have the **same cheap features computed on the true paragraph**. This
  measures the incremental value of the verdict source conditional on cheap
  passage access. **max/e** is the original raw maximum.
* The ten-reader model is reused at four, recomputing every menu feature
  within the four allowed slots. Use the historical portfolio and thresholds
  unchanged. **swap/q** and **swap/b** replace E verdicts at prediction time
  using E's scaler and coefficients, exposing possible distribution shift.
  **refit** trains a separate four-reader model, with the ten-reader endpoint
  unchanged. **window/selected** is the frozen history winner from the
  separate lexical study, including its own fold and tie rules.

## Interpretation

Start with `panels.full.em`. Compare **10/full/e-full/q**,
**10/full/e-full/b**, **10/full/e-learned**, **10/full/e-cheap**,
**10/full/e-window/selected** and **10/full/e-max/e**. The first two compare
verdict sources. The last contrasts test value over alternatives. A favorable
difference against a raw maximum alone could reflect votes or reader priors.
Use **delta/** in place of **10/** for changes in the ten-minus-four gain.

Unlike raw pointwise judgments, calibrated scores can reorder incumbents.
Write $W_4,W_{10}$ for the two winners and $C$ for the highest-scored incumbent
using **all ten** slots to compute features. The exact identity

$$
Y(W_{10})-Y(W_4) =
\underbrace{Y(W_{10})-Y(C)}_{\mathrm{release}}+
\underbrace{Y(C)-Y(W_4)}_{\mathrm{rerank}}
$$

also holds after averaging and differencing arms. **release/full/e-full/b**
and **rerank/full/e-full/b** distinguish effects on entrant eligibility at
fixed scores from effects on choosing among the original four. The intermediate
decision uses ten verdicts. It cannot be deployed at a four-call budget.

For each question take the equal mean of three single-judge payoffs. Pair
policies before averaging within and across the 32 assessment articles.
Use the original two-sided 95% article Student intervals, leave-one-article-out
extrema and linked exponential reweighting with 16,384 draws. All comparisons
are pointwise, conditional on fitted history. No multiplicity-adjusted new
claim is implied. Report all questions and F1 for sensitivity. The cost fields
describe nominal and distinct rendered verdict calls and input tokens within
question by judge. Historical fitting, retrieval, generation and batching costs
are outside those counts.
