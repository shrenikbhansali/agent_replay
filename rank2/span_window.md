# Cheap lexical controls for the SQuAD intervention

This supplemental analysis uses the same ten frozen readers, original historical
reader priority and held-out articles as [the passage study](../prereg/rank2_span_v1.md).
It does not amend that study's tests. The question is how much of the observed
benefit of passage access a cheap selector can reproduce. A particularly useful
control ranks each answer independently of the other responses, as the three
instruction judges do. A stronger ensemble can also use within-menu agreement.
Both run without new model calls or external training data.

## Commands and access

Run these payloads as separate CPU jobs after the original historical forecast
has been promoted. Between jobs, promote the first job's
`rank2_span_window.json` to `prereg/rank2_span_window.json` and preserve its hash.
The second job writes `span_window.json` in its private output directory.

~~~sh
rank2/cpu.sh python3 -B -m rank2.span_window fit
rank2/cpu.sh python3 -B -m rank2.span_window assess
~~~

The fit authenticates the original score banks and historical forecast,
reproduces the historical grade hashes, priority and direct actions, and
commits the new choices on assessment by SHA-256. The assessment command
requires a matching seal, code and input pins, plus complete reproduction of
the new fit and all action digests before requesting any assessment grades.
The original assessment report is never an input. Neither output contains raw
text, prediction maps or article-specific results. Run synthetic tests with
`python3 -B -m unittest rank2.test_span_window`.

## Which baseline answers which question?

* **membership** chooses the highest-priority supported reader and falls back
  to the historical leader. It equals the leader on every full-containment
  question. **plurality** and **f1vote** use normalized answer counts and
  mean token F1 against all eligible readers, including oneself.
* **sw** and **swd** adapt [Richardson, Burges and Renshaw (2013), Fig. 4 and
  §6](https://aclanthology.org/D13-1020.pdf#page=7). On SQuAD-normalized tokens,
  take the union of question and candidate word types. Slide a window with
  width equal to that union's size, clipped to paragraph length. Sum
  $\log(1+1/c_w)$ over matching token positions using paragraph counts $c_w$.
  Take the maximum. The distance variant subtracts the smallest position gap
  between a content question word and a content answer word absent from the
  question, divided by paragraph length minus one. Use penalty one if either
  set lacks a match. Here adjacent tokens have gap one. We use an explicit
  stop list, fixed reader priority for ties and token weights rounded to
  $10^{-12}$. These are adaptations for an extractive archive.
* **anchor** scores the neighborhood of actual normalized answer occurrences.
  For each radius 3, 8 and 20 tokens on each side, exclude the answer and
  compute the fraction of distinct, paragraph-present question content words
  covered, weighted by the same rarity function. Take the best occurrence
  separately at each radius and average. Empty support or denominator scores
  zero. A cheap lexical selector can discriminate between two present names
  even if each occurs exactly once.
* **surface** is a pointwise ridge model using binary support, historical EM,
  reader indicators and question/answer features including length, copying,
  digits and capitalization. **local** adds sliding and anchored overlap,
  nearby question bigrams, proximity, frequency, position and rarity.
  **consensus** augments surface with within-menu votes, F1, historical
  reliability of supporters and majority indicators. **local_vote** uses
  all three feature sets. Agreement is recomputed using only eligible slots.
  An old answer can change rank under the latter two rules when the menu
  expands. For **local**, a change requires an entrant to win.
* **selected** maximizes historical cross-validated EM over all seven simple
  controls and the twelve learned variants. It is an operational comparison.
  It can choose a rule that ignores local lexical evidence.

## Fit and evaluation

Ridge predicts the difference between a reader's EM and the mean EM in that
menu using features centered in the same way. This equals regression on all
within-menu pair differences with half the squared loss averaged over ordered
pairs including self-pairs. Let $G$ be the weighted feature second moment.
Add penalty $\lambda\sum_j\max(G_{jj},0.05^2)\beta_j^2$ with
$\lambda\in\{0.03,0.3,3\}$. Both widths get equal weight, then equal articles,
equal questions in each article, equal reader slots. Fit on all history.
Choose the penalty per family and the overall winner using the average of EM
at widths 4 and 10 on fully supported questions in leave-one-history-article-out
folds. Recompute historical EM, reader order, four-reader membership and all
regressions inside each fold. Ties follow the code's listed order. Assessment
uses one refitted rule for both widths and both metrics. Coefficients are
rounded to nine decimal places and final cheap scores to eleven.
The protected disruption B uses the enrolled all-reader paragraph shuffle,
including at width four. Its lexical controls reuse the same fit and choices
of hyperparameters as on the original paragraph.

Under `panels.full.em`, **10/e-selected** and **4/e-selected** compare the
uniform three-judge payoff with the selected control in points.
**delta/e-selected** compares their ten-minus-four gains. **delta/local-local_b**
is the effect of paragraph coherence on expansion for the pointwise lexical
model. **delta/eb-minus-local** subtracts that interaction from the primary
judges' E-versus-B interaction. Corresponding **local_vote** keys allow
agreement. **delta/local-surface** measures change with additional passage
features under separate historical fits. Report all questions and token F1
as sensitivities.

The estimates pair every comparison on the same questions before averaging
equally within and across the represented articles. Intervals are pointwise
two-sided 95% Student intervals over article means, conditional on history.
Delete-one extrema quantify sensitivity. The comparisons are exploratory and
do not establish equivalence or semantic reasoning. A positive residual
against one lexical family still permits other shallow explanations. A
coherence interaction comparable to that of these models would weaken an
interpretation requiring richer processing.
