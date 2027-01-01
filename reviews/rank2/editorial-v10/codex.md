## 1. Decision

**Strongest completed paper: V9, *When Does a Leaderboard Prove Who Wins at Best-of-K?***

**What I would submit: a substantially reorganized V9 incorporating the histogram note, with a narrower scientific question and considerably fewer main-text results.** I would retain the GPQA demonstration, make the joint-realizability theorem the mathematical centerpiece, and move the circular-order characterization and optimal-grid search out of the main narrative.

These are distinct judgments. V9 is an assessed manuscript. The second is a paper that I believe the existing evidence can support, but which has not yet been written.

### Why V9 wins

V9 turns a collection of impressive impossibility examples into a more consequential scientific finding: **we can distinguish a correct prediction from a conclusion logically warranted by the available evaluation evidence, and measure the difference on actual reports.**

Its decisive advance over V8 is not another example. It is the shared-uniform construction in §4.2. Separate optimization over judges previously left a legitimate objection: perhaps the extreme profiles could not coexist on common answers. V9 resolves that objection under a specified information model. Consequently, its 264 ambiguous decisions are not simply failures of a conservative algorithm.

| Draft | What it does particularly well | Why it loses or wins |
|---|---|---|
| **V6** | Excellent two-column arithmetic; substantially improves V5's three-column demonstration. Explains three different pairwise estimands and reports actual downstream disagreement. | The two independent arbitrary-order constructions consume too much space. Its 8/120 uncertainty comparison concerns individual accuracies, not winner gaps. Appendix D also describes independent tie priorities, contrary to the corrected protocol. |
| **V7** | Probably the most accessible conventional ACL opening. Leads with the fixed-answer puzzle, demotes the factorial construction, and explicitly reports failed translation replication. The IFEval example contrasts a 0.099-point lead with a 7.96-point band. | Better exposition than V6, but still cannot generally distinguish genuine ambiguity from loose bounds. |
| **V8** | Strongest presentation of the circular-order mathematics. Extends identification to pooled score multisets, adds the striking per-question construction, generalizes late-column extrapolation, and finally compares reporting uncertainty with paired prompt uncertainty. | Its 138-to-193 result is meaningful, but the unresolved decisions remain largely epistemically unclassified. The title and structure promise two papers. |
| **V9** | Defines three observation models on page one, proves joint realization, distinguishes minimax loss from particular-table loss, establishes the 515/251 contrast, and includes the damaging Even-grid control. | Wins scientifically, despite an abstract and introduction that start different stories and a main text that postpones its most important theorem until page five. |

**V8 is the strongest direct rival.** Its circular-order theorem is more memorable than V9's abstract suggests, and its mathematical narrative has greater continuity. But V9 retains that theorem while answering a question V8 cannot: when is the uncertainty genuinely unavoidable?

### The other branches

- **A and C:** The \(13!\) certificate is beautiful. The sharp margin really is \((139-11)/2560=5\%\). C improves A by following the decision onto held-out questions. Its 25.59% judge disagreement, 6.91% grade disagreement and 0.32-point mean gain teach three different lessons. But score-aware rematching is not ordinary benchmark instability, and the effect disappears under several stronger controls. The covariance result about mirroring is a worthwhile separate design contribution.
- **B and X:** B has the most spectacular probability calculation: roughly 1.4 per million versus 65%, with an attained optimum of 83.69%. **X is the strongest rival outside the V-series for originality and presentation.** Its key-free construction, exact split-triple test and connection between the attack statistic and detection are unusually coherent. But the effective intervention needs extensive, targeted coordination; the cheaper procedure fails its primary criterion, and the outside-model audit has almost no power. There is no evidence this randomization problem occurs in ordinary evaluation.
- **V1 and V2:** V1's seven-of-eight example is an exceptionally good teaching device. Its prospective decision study is honest but has little room for its proposed one-point gain even under an oracle. V2 contains serious mathematical work on optimal measurement placement; the eleven-versus-ten threshold is real, but counting printed columns is a weak proxy for an NLP research constraint.
- **V3:** The strongest practical alternative. Expansion from four to twenty changes from **+6.37 to −8.98 points** depending on the starting roster. The displacement accounting and evidence intervention are more immediately actionable than almost anything in V9. But the historical leader remains formidable, the positive expansion prediction fails, lexical controls complicate the evidence interpretation, and the quartet theorem's empirical counterpart gains 0.01 points. I would not sacrifice V9's more distinctive identification contribution for this broader empirical paper.
- **V4 and V5:** V4's \((13!)^2\) result is an extraordinary construction but combines two different freedoms. V5 correctly restores the fact that the actual pair winner wins at 32 on all five PPE tasks. That corrective fact should survive every rewrite.

## 2. What the new evidence changes

The note improves the paper **substantially**, but not by showing that leaderboards are more dangerous than we thought. In an important respect it shows the opposite.

V9's unrestricted alternatives can change the question population and grade composition. A knowledgeable reader could reasonably object that these alternatives discard information routinely available to benchmark authors. The histogram supplies a meaningful intermediate disclosure between an overall pass fraction and individual scored answers.

### The mathematics checks out

For a fixed width \(T\), define \(x_i\) as mean grade at descending score rank \(i\), and \(h_m\) as the fraction of rows with \(m\) passes. A set of \(r\) ranks can contain at most \(\min(m,r)\) passes on such a row. Therefore

\[
\sum_{i=1}^{r}x_i^\downarrow
\leq \sum_m h_m\min(m,r),
\qquad
\sum_i x_i=\sum_m mh_m.
\]

The decreasing rearrangement is essential. **This does not assume that better-ranked answers actually have higher mean grades.** Only 16 of 120 measured profiles satisfy that assumption exactly.

Sufficiency follows by clearing rational denominators, constructing the prescribed row counts, and applying integral flow separately for each judge. The displayed inequalities cover every subset cut because the largest \(r\) demands are the binding ones. Judges can then assign their binary rank patterns to the same labeled answers.

There is a particularly clean unification missing from the note: V9's unrestricted box is the special case obtained by allowing a histogram concentrated on the two integers surrounding \(TF_1\). Its rank-capacity bounds become \(\min(r,TF_1)\), already implied by the box and total. Thus the two observation models belong in **one theorem**, not two disconnected proofs.

The residual certificate is also sound: maximize a linear residual by allocating each row's passes to its largest coefficients. The rounding allowance is correctly \(0.005\) percentage points, or \(1/20000\) in accuracy units. For literal rounding, retain V9 Appendix K's distinction between attained interval endpoints and approachable suprema.

This is classical majorization and flow machinery applied to a genuinely interesting joint identification problem. Do not claim to have invented the underlying mathematics. V9 Appendix J already contains much of the histogram geometry. The advance is its unrestricted, joint, decision-level use and the empirical accounting.

### The table I would put in the paper

| Question, across the same 515 omissions | Short table | + Histogram |
|---|---:|---:|
| Archived winner strictly certified | 251 | **377** |
| Archived winner can lose under allowed replication | 264 | 138 |
| Every deterministic choice can lose more than 1 pp | 183 | 80 |
| Strictly certified among 58 measured leads above the prompt band | 38 | **58** |
| Guaranteed lead itself exceeds the band | 2 | **15** |
| Errors made by linear interpolation on archived data | 0 | 0 |

The denominator checks: \(11(26)+4(57)+1=515\), accounting for widths 32, 64 and 4. Strict coverage rises from 48.7% to 73.2%. The histogram eliminates 126/264, or 47.7%, of the previous ambiguities. Of those 126 additional certificates, **106 concern measured leads inside the prompt band**.

That last calculation is central to the interpretation.

Let \(g\) be the measured lead, \(\ell\) the lowest compatible lead, and \(b\) the separately estimated simultaneous paired prompt half-width. Three different propositions are involved:

- \(g>b\): the full archive shows a lead exceeding the estimated sampling allowance.
- \(\ell>0\): the disclosure establishes the finite-panel winner.
- \(\ell>b\): the guaranteed advantage survives that particular allowance.

All 58 above-band measured winners become certified. Only 15 guaranteed leads clear the band. The twenty newly resolved above-band cases are ten neighboring budgets on each of **two** MATH panels, not twenty independent discoveries. Only two of those twenty guaranteed margins exceed \(b\).

The histogram proof allows replication of the prescribed proportions, not necessarily realization with the original number of rows. The 377 positive certificates remain valid at the original size. The 138 alternatives are an **upper bound** on original-size ambiguities. The bootstrap distribution is not required to be reproduced by alternative panels.

These qualifications make the result more credible, not less exciting.

### The strongest objection

**Why should anyone care about certifying decisions that a trivial heuristic gets right every time?**

The evidence makes this objection stronger. Only seven omissions have disjoint leader sets at their neighboring printed sizes. Nearest-column selection misses three; even the fixed leader at two misses only 79. Requesting the missing column on all 264 uncertified cases changes zero interpolated choices.

There is no honest resolution that produces a demonstrated model-selection benefit. Nor does evaluating the same selected model on fresh prompts create a difference between identical policies.

The defensible practical contribution concerns **what researchers publish and what readers can claim**, not better decisions on these archives. A researcher can now distinguish an empirically successful extrapolation from an established result, recover missing-budget guarantees from existing reports, and see how much uncertainty disappears when the distribution of answer quality is disclosed.

The histogram requires no additional judge inference, but it is not free information: it requires graded pools and up to \(T+1\) shared counts. Where full scores are available, publishing rank means or the complete curve is simpler. Do not manufacture a storage crisis.

The oracle variation cap yielding 461 certificates is diagnostic, not a recommended assumption. A common cap of 0.10 fits only 43/120 profiles.

## 3. The paper I would submit

### Title

**When Do Short Leaderboards Determine Best-of-\(K\) Winners?**

### One-sentence discovery

A short leaderboard can predict every observed winner without establishing even half of them, and a shared description of how many answers pass per question removes nearly half of that ambiguity.

### Abstract

> Interpolating between reported best-of-\(K\) accuracies selected the winning reward model at all 515 omitted budgets across 16 archived panels. How often did the reported numbers establish that choice? We study judges that score answers individually and select the highest-scoring answer from a uniformly sampled subset of a fixed pool. Given the pool size, exact pass rate and rounded accuracies at powers of two, only 251 winners follow when the number of questions is unrestricted. Adding one histogram of passing-answer counts, shared across judges, raises this number to 377. We characterize which mean grades by rank can coexist on common binary answer pools, allowing replication, and derive checkable bounds for missing accuracies. The histogram certifies all 58 winners whose measured leads exceed a paired prompt bootstrap band, but only 15 guaranteed leads exceed that band. These gains concern what reports establish, not improved selection accuracy.

### Opening demonstration

Keep the existing GPQA figure, but put the arithmetic beside it immediately, rather than making the reader wait three pages.

Athene leads through sixteen. Two hypothetical completions preserve every tested score, grade-conditioned score multisets, balanced matching totals and all \(13\times16=208\) rounded entries. Their opposite winning margins are \(100(11.5/512)=2.246\) points.

Now show the two late columns:

| Judge | 30 | 31 | \(2F_{31}-F_{30}\) |
|---|---:|---:|---:|
| Athene | 48.27 | 48.21 | 48.15 |
| Nemotron | 47.32 | 47.39 | 47.46 |

The other eleven estimates are at most 45.91. The exact remainder is \((x_2-x_3)/496\). Therefore the guaranteed lead is at least

\[
0.69-2(100/496+0.015)=0.25677\ldots\text{ pp}.
\]

Two late columns establish what sixteen early ones do not.

Immediately disclose that the archive contains the missing scores and Athene actually wins by 0.684 points. Three-decimal percentages distinguish these particular completions already at three. This is a deliberately constructed information problem, not an observed failure of PPE. Also, the powers-of-two census **includes** 32; this opening is a different disclosure experiment.

### Eight-page allocation

| Page | Content |
|---|---|
| **1** | Abstract, GPQA forked curves, two-column calculation, central question. |
| **2** | Condensed V7 §2 and V9 §3: fixed-answer score exchange, exact invariants, actual winner. Define the finite-pool estimand and observation models. |
| **3** | Known forward rank formula; V9 §4.2 interval optimization; introduce why jointly feasible extremes matter. |
| **4** | Main histogram theorem, flow proof, unrestricted corollary, sharp decision loss and checkable residual certificate. |
| **5** | V9 §6.2 rewritten around the six-row table above. Archive composition, interpolation controls, distinction between measured and admissible losses. |
| **6** | Paired prompt uncertainty and alternative column placements, including the Even control and failed WMT22 replication. |
| **7** | Condensed V8/V9 §5.1 published audits; reporting recommendations; what a reader should request when certification fails. |
| **8** | Related work, implications, limitations, conclusion. Reserve sufficient room for explicit scope and verification instructions. |

The main theorem should state joint feasibility for **any selection of rational feasible profiles, one per judge**, on common binary rows with the prescribed histogram and allowed replication. Its decision corollary is that, for a given target budget, the worst compatible loss of choosing \(j\) is

\[
\rho_j=\max\{0,\max_{i\ne j}U_i-L_j\}.
\]

Different choices and budgets can require different witnesses. Do not imply simultaneous attainment of every judge's worst regret.

### The crucial control

Use the **80 common omissions** across the three layouts, not different sets of easy and difficult targets. Powers, Even and minimax Design certify 54, 70 and 75 strict winners. But their guaranteed leads exceed the band in **2, 34 and 15** cases.

Among the sixteen above-band cases Powers misses in this comparison, Even and Design both establish every winner; Even establishes all sixteen above the allowance, Design only seven.

This is a stronger practical lesson than the optimized grid itself: **optimizing worst reconstruction error is not optimizing the strength of scientific conclusions.** These counts are retrospective and do not justify universally recommending Even.

### Hard cuts

- **Circular order:** Keep V8 §2.2 and Appendix C as an appendix result, with a short main-text explanation of balanced rotations. Drop §2.3 from the main paper. The characterization \(f(y)=aC(y)+b([y])\) is arguably the project's most elegant theorem, but it is not required for histogram certification.
- **Fixed-answer puzzle:** Keep. It answers the important objection that all ambiguity comes from inventing different questions or changing their number.
- **Reporting design:** Retain the simple late-column identity and empirical grid comparison. Demote Theorems 2–3 on global minimax design and Appendix H's search. They optimize a different objective.
- **Published audits:** Keep both, briefly. The rubric audit establishes 245/247 decisions from intervals, one further decision using score-level and top-tie information, and genuine ambiguity at three. The instruction audit certifies only 22/900 signs; the other 878 are not demonstrated reversals. These contrasting results establish applicability and limits beyond artificial masking.
- **Drop entirely from the main argument:** factorial rematching, second-call design, call-cap tournaments, historical judge transfer and the general monotone-envelope derivation. Their inclusion makes the paper look like a project retrospective.

The strongest alternative **without the histogram** is a focused V8/V7 hybrid centered on circular identification, the fixed-answer puzzle and the two-column proof. I would seriously consider it for a theory-oriented audience. I prefer the proposed paper for ACL because it answers a realistic objection to the information model and shows quantitatively how a disclosure available to benchmark publishers changes the inference.

### Wording I would insist on

> “Our positive certificates apply at the original panel size. Our alternative constructions may require more rows with the same pass-count proportions; they do not establish that every unresolved winner can change on the original questions.”

> “The paired bootstrap band is additional information estimated from the full archive. Comparing a guaranteed lead with this band is not an exact confidence guarantee over all compatible panels.”

> “Both interpolation rules selected every archived winner. We demonstrate improved assurance, not improved selection accuracy or a prevalence of harmful reporting omissions.”

Keep the 512-row GPQA construction separate from the 508-row census with 301 prompt clusters, its 0.886-point lead and 8.891-point band.

## 4. Three changes most likely to convert a skeptic

1. **Make the histogram theorem and its unrestricted corollary one checkable result.** Supply the rational witnesses and independent arithmetic checkers, distinguishing proof verification from archive reconstruction.
2. **Put the strongest negative evidence on the first results page.** Include the seven neighbor disagreements, three nearest-column errors, zero interpolation errors, and the distinction between 58 certified signs and 15 band-clearing guarantees.
3. **Replace the catalogue of contributions with one reporting decision.** Show precisely what an evaluator should release, what a reader can prove without it, and when more columns cannot resolve uncertainty about new prompts.

**Oral potential:** credible. The sixteen-versus-two demonstration is exceptionally good presentation material, and the perfect-prediction/imperfect-identification contrast is memorable. V9 as written diffuses those strengths. The proposed rewrite could be considerably stronger.

**Outstanding-paper potential:** possible on originality and mathematical clarity, but I would not currently advocate for that distinction. The evidence establishes an unusually clean evaluation theory, not a demonstrated widespread failure or improvement in NLP practice. The strongest paper acknowledges that limitation and makes the theory valuable anyway.

I received the described main pages, V1–V9 appendices, both note pages and the additional evidence sheet. The excluded back matter for A, B, X and C is as advertised. I have assessed the arguments and supplied arithmetic, not independently executed the supplementary verification.
