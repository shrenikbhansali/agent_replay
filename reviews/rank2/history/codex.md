## 1. Verdict

**Submit I unchanged if the decision must be made today. With editorial freedom, submit a more focused version of I, built around the distinction between identifying the winner and correctly guessing the winner.** Retain the mathematical contribution introduced in D, the reporting and recovery results introduced in E, the joint construction introduced in G, and the accessible certificates developed in H and I.

I would not return to the original opponent-selection paper, nor combine the dependence, candidate-expansion and certification studies into one submission. They have become scientifically distinct projects.

**X is the strongest alternative.** It has a particularly good match between its construction, theoretical explanation and diagnostic. F has the strongest immediate practitioner motivation. Neither quite displaces I for this slot.

The reason to prefer I is not that it is latest. It contains an unusual combination: a genuine identification theorem, a striking counterexample on a recognizable benchmark, a positive result that readers can verify by hand, and evidence about when the distinction matters in practice. Its remaining weakness is that it still tries to tell too much of the project's history.

I received all ten complete manuscript texts, including their appendices: A (21 pages), B (42), X (20), C (23), D (14), E (17), F (15), G (21), H (22) and I (22). None is missing or visibly truncated. I reviewed the supplied first-page renderings as well. I have no executable supplements, underlying score arrays, analysis commitments or external reference material. The assessment below distinguishes mathematical arguments and arithmetic available in the text from computational claims requiring independent verification.

## 2. Comparative assessment

These are **retrospective comparative ARR-style overall ratings**, not estimates of historical reviews. I use 4 for conference, 3.5 for borderline conference and 3 for Findings. The distinctions within a score are meaningful editorial preferences, not additional score increments.

| Draft | Rating | Principal strength | Principal weakness | Distinguishing evidence |
|---|---:|---|---|---|
| **A** | **3.0** | Exceptional finite construction on actual reward scores, with sharp limits. | Too many questions; weak evidence of consequential ordinary instability. | §5 and Appendix I: all 720 orders of six joint judges despite preserving 13 published totals, with sharp GPQA/IFEval leads of 4.47/0.65 pp. |
| **B** | **3.5** | Changes the entire distribution of winners while preserving every row law; unusually complete extremal analysis. | Highly engineered dependence and an extraordinarily diffuse supplement. | §4: sharp 83.6856% simultaneous victory probability; Appendix N–O adds a separate incumbent-triggered test-renewal study. |
| **X** | **4.0** | A coherent intervention, observable mechanism, exact statistical test and explicit limits. | Expensive targeted construction; detector has little power using an unrelated model. | §4, Appendix A: two fresh shuffles give a conditional binomial audit; unflagged victories vanish under specified frequency-monotone alternatives. |
| **C** | **3.5** | Follows opponent selection through to decisions on held-out prompts. | Adds another paper on budget selection without resolving the central practical limitation. | §8, Appendix J: 25.59% winner and 6.91% grade disagreement on IFEval; Appendix L reports failure of the planned shared-randomness prediction. |
| **D** | **3.5** | Introduces the deepest conceptual advance: what even exhaustive matching reports identify. | The identification and call-budget studies compete for attention; the prospective trial has limited headroom. | Theorem 2, pp. 3–4: sharp integer interval for full-list successes from minimum and maximum matching totals. |
| **E** | **4.0** | Develops the inverse problem into a constructive theory of reporting and recovery. | Dense presentation; practical demand for minimax column placement remains uncertain. | Theorem 3 and Appendix C: eleven additional rounded columns are necessary and sufficient at width 64 for 0.05 pp uniform accuracy error. |
| **F** | **4.0** | Strongest direct evidence that evaluation design changes an actionable deployment conclusion. | Several distinct studies; expansion effects depend on roster, grader and historical information. | §3: expansion from random four gains 6.37 pp, while expansion from historical four loses 8.98 pp; Appendix E examines evidence and score perturbations. |
| **G** | **3.5** | Connects assignment ambiguity and hidden-score ambiguity on the same benchmark. | The factorial headline foregrounds hypothetical freedom over the more useful certification question. | Result 1 and Appendices A–B: independently attainable pair and deployment orders, including a fully balanced synthetic construction for arbitrary judge counts. |
| **H** | **4.0** | Reframes G around the reader's actual decision, with a transparent positive certificate. | Still carries considerable empirical material tangential to the reporting question. | §4.1: columns 29–31 certify Athene at 32 by at least 0.579 pp; Appendix C now contains the full identification proof. |
| **I** | **4.0** | Best balance of mathematical substance, legibility, calibrated interpretation and usable advice. | The benefit demonstrated is principally assurance, not improved choices; scope remains broad. | §4.1: two columns suffice for a 0.256 pp guaranteed lead. §6.2 adds the comparison on 22 budgets omitted from both grids; Appendix N clarifies unrestricted audit profiles. |

**Submission preference within tiers:**

1. **I, X, H, E, F** — conference-level, with different strengths.
2. **G, B, D, C** — borderline conference as written.
3. **A** — solid Findings-level contribution, insufficiently focused.

The hardest comparison is **I versus X**, rather than I versus H. X is cleaner experimentally: it uses fixed measured model responses, changes one aspect of randomization, and detects that same intervention. Its principal result does not require imagining different scalar score arrays. Its limitation is that the threat requires substantial targeted coordination, while the diagnostic is specialized to the signal used to construct it. I addresses a more enduring question that arises without an adversary: what conclusion does an incomplete evaluation actually license? Its positive results extend beyond its original benchmark. That outweighs X's superior unity.

My **standalone recommendation for I would also be 4.0**, conditional on normal scrutiny of the computational certificates. That is a judgment of the submitted paper's merits, separate from choosing it after comparing the project history. I would not award extra credit in a standalone review for controls that appear only in earlier drafts.

## 3. What changed scientifically

### A → B: From possible rankings to distributions of winners

A's strongest result is substantially better than a collection of adversarial pairwise reversals. One common test realizes an entire requested order. The construction using a 139-decision initial lead and eleven disjoint switches per rival is elegant:

\[
(139-11)/2560=0.05.
\]

The matching upper bound makes this a sharp universal winning margin, not simply an optimizer's impressive output. The other twelve ranks, however, are separated by only one decision in this construction.

A also contains the evidence that limits its own interpretation. Under independent uniform legal reassignment, the GPQA runner-up beats the leader with probability about \(1.4\times10^{-6}\). Adding three Skywork classifiers leaves only two feasible winners per task, neither from the original thirteen. Preserving each row's multiset of empirical pair difficulties fixes the original winner on every task. The corresponding histogram-preserving construction changes which rows have which difficulty totals; it does not refute that control.

B makes a genuine scientific advance by holding the **entire marginal assignment distribution** fixed and changing the dependence across rows. On GPQA it bounds the runner-up's probability of beating all twelve rivals under independence at 1.406–1.409 per million, raises it to 65.006% with a score-informed shared coin, and reports the attained maximum of 83.686%. The equality conditions are especially informative: at the optimum, wins against Athene are by one decision and losses are by at least 325.

This is a stronger oral narrative than A's. The protection results also matter: four-wise independence bounds loss of strict first place below 2% on nine of ten panels. Mere coordination within prompts cannot produce anything like the headline reversal.

But B is not evidence that normal randomization commonly fails. The fixed coin rule succeeds on four of ten panels; adding three reward models reduces the possible majority winners to one per task. The 42-page manuscript also contains what amounts to multiple additional papers.

One particularly valuable result disappeared from the main trajectory: B, Appendix N–O, derives the effect of refreshing a comparison after observing one incumbent decision. On IFEval, renewing after successes raises the runner-up's overtake probability from 1.17% to 13.45% in one round. Protecting the queried pairing can preserve the original law. This is an interesting design result, but **it changes row marginals**, unlike B's central experiment. It should not be advertised as another demonstration of the same phenomenon.

### X: A separate, successful development of B

X makes the dependence question more natural for NLP. Uniform option shuffling is familiar, and the procedure needs neither the answer key nor rivals' predictions. Mistral's strict-first probability on six-model balanced MMLU rises from approximately 3.3% to 65.68%, with unchanged expected accuracies.

The central methodological accomplishment is the connection between the intervention and its audit. Conditional on a split triple of answers under the null, the original answer is the singleton with probability \(1/3\). The binomial test follows from exchangeability and independence across questions. Equation 6 then connects the expected signed test statistic to answer frequency. This is a persuasive mechanism, not merely an empirical detector.

The appendices materially strengthen X:

- The same target is retained across expanded rosters, including when it ranks sixth.
- The cheap three-draw construction fails the joint criterion in all eight settings.
- Removing all content-flagged and tied questions leaves only one passing setting, but worst-case tie resolution on the **original questions** still certifies the six-model ARC-C and OpenBookQA reversals. Those are different robustness questions.
- An equal-frequency counterexample defeats the diagnostic even conditional on winning.

The limitations are consequential. The target was originally chosen after grade-based exploration. The 99.94% MMLU detection probability is for auditing Mistral itself under the designated procedure; an outside model gives 4.69%. The asymptotic theorem concerns the joint event of winning and escaping detection for a restricted sampler class. It is not general detection of dependence.

X deserves independent consideration, not treatment as an abandoned preliminary version of I.

### B → C: Returning to opponents, but finally measuring consequences

C returns to A's title, figure and core construction. It is not merely A with ACL formatting. It removes the duplicated introduction, introduces prompt-grouped selection and deployment, adds rescoring evidence, and studies the portability of maximizing budgets.

The IFEval result is important because it distinguishes **changing the judge**, **changing the grade of the selected answer**, and **changing mean utility**. Two independent legal files select different judges 25.59% of the time and disagree in grade on 6.91% of held-out rows. Averaging assignments improves accuracy by only 0.32 pp. Three tasks show no observed switches. Neither disagreement percentage is an accuracy loss.

C's Appendix K also preserves important credibility checks developed in B. With an alternative numerical implementation, every protected winner survives, but only 13 of 720 complete orders survive when only the first gap is protected. Protecting every gap retains all 720 under numerical replay, yet only four under a changed instruction. That is unusually useful evidence about what a finite certificate does and does not establish.

The budget study is less compelling as part of this paper. The four-model MBPP+ reversal is retrospective, and no task leader changes. Appendix L explicitly records failure of the prospective primary prediction. Its distinction between optimizing on a shuffle and evaluating a selected budget on another is sound, but it distracts from opponent selection.

### C → D: The most important change of course

D stops asking only what different tests can do to fixed judges and asks what a fixed collection of reports reveals about unobserved scores.

**The strongest single scientific contribution in the project is D's identification theorem**, subsequently refined in E–I. With strict scalar rankings, fixed mixed grade composition, at least two rows and all indexed equal-exposure matching totals, the universally identified averages are exactly those of

\[
f(y)=aC(y)+b([y]),
\]

where \(C\) is full-grid win count and \([y]\) is the ranked grade sequence up to rotation.

The rectangle contrasts reveal the circular sequence; compensating rotations explain the remaining ambiguity. The consequence for linear rank statistics is particularly clean: exactly affine weights survive, hence only best-of-one and best-of-two among the uniform-subset selection accuracies.

The result goes substantially beyond observing that pairwise accuracy and reranking can disagree. It characterizes what survives even an unusually informative disclosure. D's additional sharp full-list interval and Appendix A's construction concealing exactly one budget are worthwhile results that later versions largely leave behind.

D also improves experimental credibility through separate pilot, selection and deployment questions, common cost caps, multiple competing policies, and a prespecified primary comparison. The three early-direct versus pairwise successive-halving gains are −0.255, −0.436 and −0.106 pp. But E, Appendix H, supplies a decisive qualification: even an oracle could improve on the pair baseline by only 0.359, 0.902 and 0.137 pp on these realized panels. The one-point target was unattainable. This is evidence against a general recommendation for direct evaluation, not a powerful test of its benefits where the proxy actually fails.

### D → E: Turning impossibility into an actionable method

E makes the strongest constructive advance. The known finite-subset formula becomes an inverse problem over mean grades by rank. The manuscript distinguishes:

- recovering an entire curve;
- bounding regret at one budget;
- determining whether an actual printed table settles a choice.

The distinction matters. The exact eleven-column result at width 64 is technically impressive, especially the use of noiseless ordering properties to certify noisy designs. But the table-specific audit is more practically valuable.

The published rubric comparison is the best external illustration. Ordinary profile intervals certify 245 of 247 omitted winners; five-level score structure and a top-tie frequency constraint establish one more. At three candidates, two explicit compatible panels give different winners. Conversely, only 22 of 900 omitted signs are certified in the instruction-change audit. Failure to certify the remainder does not establish that they can reverse.

E also uncovers the project's most consequential negative result, reinforced by G–I: **the improved reporting guarantees have not demonstrated better model choices than straightforward interpolation in the masked evaluations.** That should determine the paper's claim. It is a certification method, not an empirically superior predictor.

### E → F → G: A valuable detour, then a synthesis

F changes the estimand. Uniform subsets of a fixed pool are replaced by menus of named generators. This is not an extension of the missing-column theorem: even a complete uniform-subset curve can discard the identities needed to evaluate a restricted roster.

Its strongest evidence is the five-task reversal in expansion value. From the historical four, coverage rises from 88.07% to 92.60%, but the judge makes 4.40 beneficial replacements per hundred questions and 13.38 harmful ones. The historical leader alone beats the judged four by 2.58 pp on average, although that result is sensitive to Knights and Knaves.

F also correctly distinguishes an interaction from a main effect. Supplying evidence improves the expansion effect by 13.57 pp on Natural Questions, but expansion with evidence is only +1.75 pp with an interval spanning zero. On RAGTruth, evidence reduces the loss but does not eliminate it. Lexical matching and generator offsets are essential controls; the former prevents attributing the interaction to reasoning. The broad parser-error sensitivity range and Appendix E's score perturbation analysis further limit claims about semantic quality.

F has strong oral potential as an empirical evaluation paper. Its separate sharp 18.75-point quartet regret theorem is less well integrated: historically matching judges to schedules gains only 0.01 points over swapping them. That null is not an estimate of the theorem's worst case.

G returns to E and connects it to A. This is scientifically worthwhile. The two operations commute because the hypothetical score exchanges avoid slots used in every allowed rematching. Consequently any pair-test order can coexist with any deployment order under the stated disclosures. Appendix B's balanced synthetic example shows the issue is not exclusively missing slot coverage.

But G's title encourages readers to remember two arbitrary rankings rather than two fundamentally different interventions. **Only the first ranking is obtained on the original scores.** The second requires hypothetical, often extreme, within-grade exchanges. The stronger early-column constraints establish two opposing winners, not all \(13!\) orders.

### G → H → I: Better framing and better positive evidence

H makes the correct editorial choice: lead with the question of whether the actual winner is recoverable. It foregrounds the agreement between the original pair winner and best-of-32 on all five PPE tasks, moves the detailed identification proof to Appendix C, and introduces the three-column certificate. It also makes abstention explicit after the alphabetical fallback loses 7.79 pp on Chinese–English translation.

I improves this further. Its two-column identity is directly checkable:

\[
2F_{31}-F_{30}=F_{32}+\frac{x_2-x_3}{496}.
\]

From the printed estimates, the guaranteed gap is at least

\[
0.69-2(100/496+0.015)>0.256\text{ pp}.
\]

The third column reduces the residual and raises the guarantee to 0.579 pp. This is a much better illustration of the method than an abstract optimization result alone.

I also explains the distinction between PPE pairs, equally weighted within-row AUC and uniform-subset \(F_2\); moves the exploratory matched-cost study to Appendix M; reports the common-omission comparison; names the additional IFEval winner; and narrows the prompt-uncertainty conclusion to individual accuracies rather than winner gaps. These are material improvements.

## 4. Correctness and interpretation requiring attention

I find no clear fatal defect in the central identification proof, the finite-rank formula, the two late extrapolation identities or X's exchangeability argument. Several qualifications should nevertheless be addressed.

1. **Tie handling changes across versions.** C, Appendix J, derives grade disagreement under a common random slot priority. G, Appendix C, and H/I, Appendix D, describe independent uniform choices for distinct winners while retaining 6.91%. These need not give the same answer when tied top sets overlap. Reconcile the definition against the existing calculations or omit that number. I cannot establish which implementation produced it.
2. **Exact claims depend on unavailable witnesses.** The switch arithmetic is sound conditional on the reported bases; the existence of those bases, all score exchanges, coupling certificates and optimal-grid search coverage cannot be verified from prose. B, Appendix U, appropriately acknowledges that grouped subtotals alone cannot prove feasible row choices.
3. **Keep the observation models separate.** The strict-order circular characterization does not automatically extend to mixed-grade ties. The PPE five-pair test is not an equal-exposure full-pool disclosure. Real calibration conditional on each individual question is not preserved by the cross-question exchanges.
4. **Do not confuse scarcity of observed reversals with proof of stability.** Of 589 judge pairs, 525 retain a weak order, and no crossing clears the stated simultaneous prompt band. This is informative but not a population equivalence result. Likewise the eight-of-120 comparison concerns individual accuracy uncertainty, not paired winner uncertainty.

The strongest missing control from the early work is the expanded-roster and frozen-transfer evidence. The late paper should retain a concise version wherever it discusses actual sensitivity, rather than letting the original thirteen stand for reward models generally.

## 5. The eight-page paper I would submit

### Title

**Which Reward Model Wins at 32? What Pairwise Scores and Short Leaderboards Can Certify**

### One-sentence claim

On fixed candidate pools, even exhaustive balanced pair totals need not determine selection accuracy beyond two candidates, but appropriately chosen rounded selection accuracies can certify winners at unreported budgets.

### Proposed abstract — 143 words

> A reward model wins a pairwise evaluation. Can a reader establish that it also selects the best answer from 32 candidates? On five Preference Proxy Evaluations tasks, the released pairwise winner does win at 32. Yet on GPQA, two hypothetical score tables agree on every tested score, every balanced pairing total and the first sixteen rounded selection accuracies, while giving opposite winners at 32 by 2.25 percentage points. We characterize exactly what exhaustive balanced pairing identifies under strict rankings. We then derive bounds on selection accuracy from incomplete tables. On the same GPQA answers, two later columns suffice to certify the actual winner. In a published rubric comparison, our audit resolves 246 of 247 omitted winners. Redesigned tables certify more choices on two masked mathematics panels, although simple interpolation already chooses correctly. Our guarantees concern the evaluated answers, not generalization to new questions.

### Page plan

| Pages | Content |
|---|---|
| **1** | I's opening question and hypothetical GPQA curves. State the actual five-task agreement immediately. |
| **2** | Define the fixed-pool target, distinguish the three pair metrics, and introduce the score-exchange example. |
| **3** | G's joint construction, shortened. Separate measured rematching from hypothetical completion and distinguish the two disclosure levels. |
| **4** | D/E identification theorem, with one small worked example and the essential proof. |
| **5** | I's two- and three-column calculations, followed by the general interval audit and regret bound. |
| **6** | E's reporting-design result, compact summary of optimal grids, and the two published-table audits. |
| **7** | Masked mathematics and WMT22 results, interpolation comparison, archive census and prompt uncertainty. |
| **8** | Practical reporting recommendations, related work, limitations, and conclusion. |

### Specific editorial decisions

**Import or retain:**

- From **A/C**, the common-test construction, the independent-draw comparison, and a short statement of the enlarged-field control.
- From **D**, the identification argument and its explicit separation of fixed scores from fixed reports.
- From **E**, the recovery formulation, the distinction between deterministic and randomized guarantees, and the published-table evidence.
- From **G**, the compatible pair/deployment orders and the balanced counterexample.
- From **H/I**, the narrative, numerical certificates, calibration qualifications, honest interpolation baseline, and the failed translation replication.

**Move to the appendix:** optimal-placement proof and search certificates; detailed exchange construction; D's sharp full-list interval; E's monotonicity sensitivity; prompt resampling; complete archive census; WMT22 protocols; and a concise account of the matched-score and prespecified cost studies. Preserve the oracle-headroom calculation.

**Cut entirely:** B's dependence and renewal investigations, X's shuffle audit, C's maximizing-budget study, F's menu and evidence experiments, and the full two-pass judge-design tournament. These are not weak results. They answer different questions. The paper should also stop treating a large factorial as its principal measure of importance.

### Strongest objection

Why solve a difficult column-placement problem when an evaluator with the scores can simply publish the complete curve—and when interpolation already picked the correct winners?

That objection is substantial. The answer is to make **auditing existing reports** the primary application and optimal column placement the secondary result. The rubric audit demonstrates a genuine distinction between a decision guaranteed by published summaries and one that cannot be recovered from them. The method also supplies principled reasons to abstain. For new evaluations, recommending the full curve or mean grade by rank is the correct advice, even though it makes the elaborate optimization unnecessary.

### Oral and award assessment

There is a credible **oral case** for the edited paper. The sequence “sixteen columns cannot establish the winner; two can; here is the arithmetic” is memorable, scientifically substantive and unusually easy to communicate. X and F also have credible oral narratives for different reasons.

I would **not make an award recommendation on the present evidence**. The theoretical contribution is strong, but the empirical advantages concern assurance more than better decisions, the useful published-table examples are limited, and the large computational certificates remain unverified here. A focused conference submission that makes those boundaries explicit is the strongest use of the slot.
