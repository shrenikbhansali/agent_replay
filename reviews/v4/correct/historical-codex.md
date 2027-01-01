**Submit E over D, narrowly.** D has the cleaner demonstration of a particular training effect. E has the more important account of what verified supervision leaves unspecified, and a genuinely informative new test of that account. I would take the additional scientific ambition despite some loss of narrative concentration.

| Manuscript | Soundness | Excitement | Overall |
|---|---:|---:|---:|
| E | 4.0 | 4.5 | 4.5 |
| D | 4.5 | 4.0 | 4.0 |

- **Acceptance:** I would champion both for the main conference. Neither depends on a speculative interpretation of model internals to make a substantial contribution.
- **Oral:** I would champion E. Its opening counterexample, moving conditional boundary and verification experiment together warrant discussion beyond the immediate community studying model aggregation.
- **Outstanding Paper:** I would not champion either today. E is borderline, but its most promising explanation has not yet predicted what students learn from selection in the opposite direction. D establishes an unusually striking sufficiency result without establishing comparable importance in ordinary collections.

My order **as submitted** is **E > D > R12 > T11 > B**. The middle comparisons are close. E states the strongest general idea; D presents the strongest evidence for its narrowly stated central claim; R12 is the best written. T11 contains the earlier idea I would most regret losing.

## How the scientific question evolved

I can check B, R12, T11, D and E directly, including their supplied appendices. For the other IDs, the following genealogy relies on the preliminary memos and their page references, not independent inspection.

The early R manuscripts move from learning defaults, recovering rules and allocating practice toward asking what successful training examples actually communicate. R04–R05 are important conceptual relatives: the usefulness of identical exposures can depend on the receiving system, and an improved system need not contain an improved standalone learner. R06–R09 are closer ancestors, particularly R08’s question about transmitting specific errors through successful demonstrations. R10–R11 establish the paired tie-assignment experiment and pursue prediction and intervention (origins memo, R04–R05, pp. 2–7; R06–R11, pp. 1–8).

The parallel archive should not be treated as successive failed attempts at E. The sequential audit papers P01–P03 and opponent/dependence papers C, A, P06 and P07 are independent research contributions. P04–P05 are intellectual relatives through hidden preference conventions, not replications of supervised learning with visible proposals (parallel memo, especially P05, pp. 2–8; P07, pp. 2–6). Indeed, R12’s own hidden-alternative experiment finds a 5.35-nat sequence-margin change but fails its normalized-margin criterion (R12, p. 17, Table 17). One cannot simply import the stronger interpretation of that line into E.

The training archive divides into two increasingly distinct questions. T01–T03 and B ask where positional dependence enters and how to identify it. T04–T11 ask what survives when demonstrations are numerical, a judge disappears, and another model becomes the teacher (training memo, T01–T11). E reunites these questions conceptually, but not experimentally.

### R12: the strongest earlier complete manuscript

R12’s opening problem is excellent: replace a solver that independently solves 30 additional Python questions; why does the system gain anywhere from less than one to roughly 21 successes? The paper follows that question through a matched training intervention, a frozen-reader substitution, and a chronological confirmation (R12, pp. 1–5).

The key estimand is the interaction in Eq. 3, not the position gap on conflicts. All **934 SQL and 340 Python questions** remain in the denominator, including double failures. The favored-slot upgrade advantage is 4.80–5.60 points. The decomposition shows that preferential placement transmits regressions as well as improvements, and exact correct copies account for 4.31 points of each Python interaction (pp. 4–5, 12–13, Tables 3, 7–9).

Its practical honesty distinguishes it. The best trained Python reader averages 28.58%, unadapted Qwen gets 30.15%, and the public-test fallback gets 33.24%. The development ranking would make the same fallback decisions. Even the attractive prospective forecast, with 0.57-point mean absolute error, loses to a retrospective carry-forward baseline at 0.43; transfer forecasts also miss badly in places (pp. 5–7, 14).

R12’s most useful warning is that reducing Qwen’s capped TabMWP position gap from 54.97 to 3.32 points costs **16.17 points of overall accuracy**. The loss shrinks to 1.11 with the full training pool, which also changes training volume (pp. 7, 16, Table 14). That is a more consequential qualification than another large conflict effect.

### T11: the strongest earlier idea

T11 asks whether a judge’s lettering can affect a second-generation student after neither the judge nor its letters remain, despite checking every demonstrated arithmetic step. That is a harder and more interesting claim about synthetic supervision than ordinary positional imitation.

The distinction between experiments matters. In the principal chain, reshuffling fixes replies **within** each lettering; across letterings, coverage, replies and training volume can change. The separate matched chain fixes reply collections across histories too, retaining only 330–432 of 1,036 candidate second-round ties per fit. Its six accuracy effects of 13.8–35.3 points establish sufficiency under joint screening, not prevalence (T11, pp. 2–5, 10–11, 18, Table 18).

T11 also distinguishes a residual of 1.3 points after averaging signed fits from **4.4 points when taking magnitudes within fits**. Worse-placement accuracy rises from 31.9% to 42.9%, better-placement accuracy falls from 60.4% to 48.7%, and the mean loses 0.4 points. These are correctness-ordered stress tests, not directly implementable schedules (pp. 3–4, 16–17).

The estimated 21.7 versus 7.4 points attributable to reshuffling ties versus singles are informative, but the stronger joint prediction fails. The judge was selected for sensitivity; the one-generation matched result is substantially weaker with another judge, and free explanations pass only two of six comparisons (pp. 4–6, 9, 17–18). These qualifications put T11 just behind R12 as a finished manuscript, despite its higher conceptual ceiling.

## B, D and E: what actually improved?

B already contains much of what might initially look new in E: the opposed continuation, the inference exchange, the equal-heading construction, conditional odds at fixed program credit, and a first-seed five-level sweep (B, pp. 3–6, 17–24). D improves the argument by displaying the factorial comparison directly, strengthening the practical comparison beyond B’s one-fit pilot, and bringing checked arithmetic, transmission and released-list evidence into the narrative.

D’s decisive example is OLMo on APPS. Holding continuation credit fixed for the first slot, changing only credit at the first difference moves the signed order gap from **+68.6 to −52.8** points. Holding that first decision fixed, changing continuation credit never reverses the sign. The 121.4-point difference here is a difference of raw gaps, not the half-difference \(C\). Across panels the corresponding first-decision changes are 73.5–150.9 points, versus at most 15.8 for later assignments (D, pp. 3, 15, Table 9). The latter analysis is explicitly post hoc.

The headline behavioral event is likewise well supported but easy to overstate. FIRST produces 1,034 events among 5,742 problem–family–seed opportunities, or 1,034 among 2,630 joint unaided successes. The union covers 456 of 957 distinct conflicts; only ten exhibit the event in every fit. NEXT has two despite more joint solo successes. The new-proposer test yields 183 events in 666 comparisons over **111 conflicts**, not 666 new problems. On all 542 transfer problems Mistral alone scores 73.6%, above either assisted writer; no assisted policy in D’s transfer table recovers a problem when neither proposal passes (D, pp. 4–5, 16, 20–22, Tables 12, 20–24).

These are shared results across B, D and E, not accumulating evidence. Nor should R12’s 457 BIRD conflicts and smaller SQL effects be read as earlier estimates of precisely the same intervention: its original conflict study trains on 1,482 Spider questions with rank-eight adapters, whereas E uses 520 selected BIRD questions with rank-16 adapters and reports 460 BIRD conflicts. The three-question discrepancy itself is not resolved by the supplied descriptions (R12, pp. 2–3, 11; E, pp. 2, 11–12).

D’s limits are substantive. Later credit has a measurable coefficient of 4.17 points on OLMo/APPS. None of twelve matched-magnitude program comparisons, or twelve numerical comparisons, clears the stated stronger criterion (D, pp. 13, 16, 32). One token can suffice at ordinary strength; privileged influence per unit of parameter change remains unproved. E deserves credit for moving this qualification into the main argument (E, pp. 4, 13–15).

## Why E nevertheless wins

**The conditional-boundary experiment is the principal intellectual advance.** E’s Figure 1 makes the problem accessible: matching program, heading and output-position marginals does not match program choice conditional on the heading. The distinction between greedy generation and sampling a complete reply is essential (E, pp. 1–2, 12–13).

E then goes beyond D’s fixed-\(q\) experiment. Equation 3 predicts a switch at \(\rho=1-q\). Holding \(\rho=3/4\) while changing \(q\) from \(5/32\) to \(14/32\) preserves both the favored tag and the aggregate disadvantage of its program, yet changes its conditional majority. All six means reverse. This discriminates against a fixed association threshold and an unconditional first-choice explanation (E, pp. 3–4, Table 2).

It is not a quantitative theory of neural learning. One OLMo/APPS seed gives −5.73, failing the joint criterion. No panel establishes matched-odds equivalence at both settings; one Spider comparison differs by 23.17 points. Varying \(q\) also changes program credit, and matching one conditional odds ratio does not match exposure or the other conditional (E, pp. 13–14, Tables 9–10). The prediction is valuable precisely because its limits are measurable.

**There is a correctable headline reporting error.** E’s Table 1 gives 1,998 SQL and 108 APPS four-flip events, totaling 2,106. The prose instead gives 1,764 and 90, totaling 1,854. These are the stricter twelve-copy counts, as confirmed by D, p. 25, Table 31. E’s own aggregate counts and distinction between events are otherwise consistent (E, pp. 2, 13–14). Correct the subgroup labels. This lowers my soundness assessment but does not overturn the result.

### The more consequential extension: selection without ties

Equation 5 is elementary; the experimental use of it is not. Correctness filtering changes initially fair advice into 70.07%-correct advice for OLMo and 41.55%-correct advice for Mistral on GSM8K. The signs repeat on BIRD. Only OLMo qualifies for the positive-selection student experiment. The teacher supplies a choice; execution supplies the numerical trace (E, pp. 6–7, 17–18).

Keeping versus redrawing the suggestion **after** verification fixes the selected problems and targets. Sensitivity to the specified wrong result increases by 13.25 and 14.06 points under Keep, with positive adjusted intervals. Full-trace and paraphrase results support the behavioral specificity (E, pp. 18–20, Tables 20–25).

But Remove is decisive counterevidence to a stronger interpretation. Qwen’s sensitivity without suggestions during adaptation is 22.54 points, against 19.23 under Keep. Neither family establishes a Keep–Remove difference. Redraw may actively suppress susceptibility rather than simply remove reliance created by filtering. Similarly, Oppose produces near-zero sensitivity rather than the predicted opposite preference, and equalizing the first arithmetic disagreement leaves 46.16 and 32.21 points of sensitivity contrast. The operand-edit result is explicitly a separate **positional** experiment, not a Keep–Redraw control (E, pp. 6, 18–19, 21).

E therefore expands explanatory ambition while relinquishing two harder demonstrations: T11’s integrated multigeneration transmission and R12’s convincing operational evaluation. It retains a selected matched relay in Appendix F, but not T11’s full argument.

## Evidence that should determine the emphasis

The advice evaluation uses 924 selected conflicts from 8,029 questions, weighting tasks equally. Redraw gains 10.73/9.62 points under wrong advice but loses 11.11/10.31 under right advice. The approximately zero balanced mean is not equivalence. The break-even calculation assumes constant reliability across problems; no users were sampled. On 768 broader, potentially overlapping questions, even the better Keep/Redraw policies trail direct execution of the stronger proposer, 60.16% (E, pp. 5–8, 19–20).

**The strongest neglected finding** is E’s cross-seed analysis. Between-policy disagreement exceeds within-policy disagreement by 4.23 and 4.82 points with advice, against 0.53 and 0.74 without. The identity on pp. 20–21 explains why this measures systematic prompt-dependent effects under independent seed sampling. It answers the objection that the impressive gross correction and regression counts merely reflect training noise. Promote this, while retaining the qualification that the twenty ordered seed pairs are dependent.

The harder whole-workload test also deserves main-text space. Neither MATH nor TACO meets the joint placement-effect criterion; correct copies account for more than the net change. Voting solves 297 of 302 MATH questions with an available pass, and the TACO screen scores 44.14% against 28.56–32.77% for the writers (E, pp. 21–22). The surprising proposal-free Qwen gaps are an important research lead, not evidence of lost knowledge: the unadapted model is substantially better, prompt changes matter, and OLMo does not reproduce the pattern.

**Leave out the 1,068-token public-list pilot from the main story.** It uses 139 previously examined longer lists, combines 753 first and 315 later decisions, changes input contexts, and loses mean accuracy (E, pp. 5, 16). Restore instead the 256-problem paired full-versus-reduced-list result and its accuracy cost (D, pp. 7, 34; T11, p. 19). The released-order gain of 3.23 points for Qwen versus an uncertain 0.83 for OLMo is also worth retaining. R12’s larger permutation effects concern a different index-prediction objective, broader intervention and 400 test problems, not a regression in E (R12, pp. 3, 17).

## The next paper I would want

**The sentence to remember:** *Verification determines which answers survive, but the contexts paired with those answers can teach a model exactly when to make a predictable mistake.*

Keep E’s opening, moving boundary, no-tie intervention and reliability-dependent evaluation. Restore D’s compact factorial example, T11’s distinction between matching within and across histories, and R12’s insistence on absolute performance and simple alternatives. Correct the counts and separate the positional operand study from the advice evidence. These are editorial changes; **no additional experiment is necessary for conference acceptance**.

For Outstanding Paper consideration, my smallest discriminating experiment would test the already observed **negative-selection branch**. Use Mistral’s recorded single-success choices, retain its verified examples, and fit paired Keep and Redraw students with the same controls. Specify in advance a negative Keep-minus-Redraw sensitivity contrast on a fresh conflict bank, with specific wrong traces, accuracy under both advice conditions and format adherence reported. Evaluate the existing positive-selection students there too.

If the student contrast reverses with the teacher’s selection direction in both families, I would reconsider E for Outstanding Paper: the collection audit would have predicted a new downstream error pattern rather than merely diagnosed an existing one. If Redraw again reduces sensitivity regardless of the selection sign, or a sufficiently precise test excludes meaningful negative transfer, I would retain the narrower conference-and-oral judgment. An imprecise null would leave the question open.

My main uncertainty is whether students learn the **direction of the association created by verification**, or whether randomized exposure mainly teaches them to discount an already influential cue. That distinction, more than another dramatic demonstration of copying, determines how far this research can travel.
