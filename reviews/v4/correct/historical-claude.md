# Historical ACL review of E, compared with D

## Submission choice

**As written, I would submit D, not E.**

- **E has the better question.** It asks what a model learns when every demonstration passes verification, and it adds a real new test: moving the conditional boundary (Eq. 3, Table 2, p.4).
- **D has the better evidence.** It makes one coherent argument that credit at the first differing token decides which wrong program a model copies, and it supports that argument with harder controls.
- **E's main addition is its weakest part.** It claims that filtering a teacher's successes turns a random suggestion into a cue that students learn. E's own table does not isolate that mechanism.

My separate judgments:

- **Acceptance.** I would champion D for a main-conference slot. I would not champion E above borderline.
- **Oral.** I would not champion either as submitted. If the programme needed one, D is closer, because its question survives in one clear figure: the 2×2 table on D p.3.
- **Outstanding Paper.** Neither. D's public-data effect is modest, and its main public-data claim in the abstract is a retrospective emphasis (D Table 45 caption). E's headline mechanism is not isolated.

| | Soundness | Excitement | Overall |
|---|---|---|---|
| **D** | 4.0 | 3.5 | 4.0 (conference) |
| **E** | 3.5 | 4.0 | 3.5 (borderline conference) |

**Compact order of the finalists as submitted: D > E.**

## Coverage

I read E, D, B, R12 and T11 in full, and the eight main-page images of E and D.

The three memos cite drafts I do not have: R01–R11, T01–T10, and C, A and P01–P07. I have not verified any claim that rests only on those drafts. The IDs in the "parallel" memo (C, A, P0x) do not match this lineage at all, so I set that memo aside except where it repeats checks I could run myself.

Many measurements are shared across versions:

- E Table 1 = D Table 4 = B Table 4.
- E Table 3 = D Table 10 = B Table 9.
- The inference-exchange counts (6,905/7,002) appear in B, D and E.
- The operand-edit result (12.9–36.5 pp) appears in D Appendix K and E Appendix F.

Each of these is one measurement reprinted, not a replication.

## The question across the archive

**Independent papers, not ancestors:**

- **R12** asks whether a tie rule decides where a solver upgrade pays off.
  - The interaction I is 4.80–5.60 pp on full denominators, with a preregistered Python confirmation (R12 Table 3, p.4).
  - Its own analysis caps the claim: exact copies account for about 4.31 of roughly 5 pp (p.5).
  - It reports that a public-test fallback at 33.24% beats every trained reader (p.6).
- **T11** asks whether a judge's lettering survives two rounds of verified distillation.
  - It decomposes the effect into ties versus single successes (Table 3; contributions U and V).

**Direct ancestors:**

- **B → D.** D adds arithmetic writing (D Table 3), cross-family inheritance (D p.5), and GenSelect display reversal with a distractor control (D p.7). It moves B's inference exchange to Appendix H.
- **D → E.** E reorganizes D around "context of credit." It adds the boundary-move test and the advice study (§5). It demotes inheritance, arithmetic writing and the GenSelect display result to appendices.
- **T11 → E §5.2.** T11's single-success acceptance asymmetry is the direct ancestor of E's Eq. 5: 73.3% acceptance when the correct proposal is first versus 39.8% when second, under AB (T11 Table 2, p.3).

**Where each version leads:**

- **Strongest idea: E.** It claims verification constrains *what* is taught but not *in which context*, and that a filter can make a cue predictive without any tie (Eq. 5, Table 4).
- **Strongest evidence: D** among the finalists, with R12 stronger on consequence.
- **Best written: R12.** It has one question, full denominators, and a stated limit. E is clear sentence by sentence but packs about six interventions into eight pages.

**Ambition has grown; harder claims have gone missing.** Three results disappear from E's main text:

- R12's deployment consequence.
- D's demonstration that a position preference crosses to another model family through step-verified traces (D p.5).
- D's public display intervention (D pp.6–7).

E's main text replaces the last with a near-null single-label change (≤0.6 pp) and a post hoc 139-list pilot (E p.5).

## What E establishes

**1. The heading construction (E p.2, Table 1; Appendix A.1).**
- Replies match on marginals at every output position, yet four-grade flips occur 2,106 times and mirror flips never.
- This is the cleanest "identical counts, opposite mistakes" demonstration in the archive.
- It is also largely copying: E p.2 says "This is largely a change in which program gets copied," and 1,854 of the 2,106 flips are exact reproductions.

**2. The boundary-move test (Table 2, p.4; Table 9).**
- The two q values were specified before training. The sign reverses in all six panel means.
- Five panels pass the five-seed joint criterion. One APPS OLMo seed misses (−5.73), so OLMo fails the two-domain family criterion.
- Matching the odds does not match magnitudes: 23.17 pp apart for Spider OLMo (Table 9).
- This is genuine prediction, reported candidly. It is the one clear scientific advance over D.

**3. Honest demotion of the "one token" mechanism (p.4; Appendix B).**
- E states that comparisons at matched gradient or update size fail to establish an advantage for j.
- D reports the same null only in its Appendix L, so E is more candid here.

## Denominators and baselines

**Four-flip counts: a misattribution on E p.2.**
- E writes "1,764 of 4,590 SQL comparisons versus 90 of 1,152 on APPS."
- Those figures sum to 1,854, the exact-copy subset: the Copy 12 column of D Table 31 gives 389+565+371+439 = 1,764 and 71+19 = 90. D p.6 attaches them correctly.
- The four-flip rates from E Table 1 are 1,998/4,590 (43.5%) for SQL and 108/1,152 (9.4%) for APPS.
- The conclusion ("more common in SQL") survives. This is an editorial error, but it sits beside the headline.

**Pooled versus problem-level counts.**
- 2,106/5,742 (36.7%) pools seeds and families.
- The joint unaided-success error is 1,034/5,742 comparisons. Conditioned on joint solo success it is 1,034/2,630 (39.3%; D Appendix C). At problem level it is 456/957 versus 2 (E p.4).
- Only the last figure is close to independent evidence, and even it reuses development cohorts (D Appendix A).

**Advice study.**
- It uses 924 of 8,029 problems (p.5).
- On a broader sample of 256 questions per task, Redraw changes accuracy by −0.16 and +0.63 pp (p.7; Table 26).
- Executing the stronger proposer's expression scores 60.16%, above the best student (57.32% Qwen, 51.17% OLMo).

**Program study.**
- The stronger solver alone beats the writers: 73.6% versus 69.7% and 67.9% (Appendix B).
- The single-presentation references on BIRD (Solver 43.5%, Check 44.4%) beat every BIRD writer in Table 16 (at most 42.9%).
- This mirrors R12's fallback. It does not undercut the sensitivity claim, but it does undercut any utility claim.

**Public data (E p.5).**
- 753 ties; the first passing solution is chosen 57.1% of the time versus 40.1% expected under a uniform draw.
- R12's 22.00/15.25 pp reductions (R12 p.3) come from permuting all candidates, including single winners. They are not comparable to E's single-label change, and R12 says so.

**Counterevidence in E's own appendices:**
- *Harder whole-workload test (Appendix F).* On MATH and TACO with four verified responses, the pairing effect is 1.91–6.77 pp and fails the stated criterion. Correct copies account for more than the net change.
- *Proposals removed (Appendix F).* With no proposals, frozen MATH students fall far below the unadapted model: 39.06% or 14.58% versus 69.53% on MATH. E says the confounds block inference, yet this is an unreported capability cost.
- *Teacher direction is wording-dependent (Table 19).* "Another reader" flips OLMo's sign. The enrichment direction in Eq. 5 is therefore not a stable property of a teacher.

## The central technical and framing flaw

**The evidence.** E Table 5 (p.7) and Table 22 (Appendix D) undercut the §5.2 transmission story:

- *Remove versus Keep.* Remove, which trains with no suggestion at all, gives Qwen *higher* sensitivity than Keep: 22.54 versus 19.23. OLMo's Remove is close to Keep: 14.96 versus 18.25.
- *Intervals.* Keep−Remove is −3.31 [−12.49, 3.21] for Qwen and +3.28 [−0.27, 8.00] for OLMo. Seed-level values for Qwen range from −15.35 to +4.13 (Table 25).
- *Base model.* S is only 3.63 and 1.20, but Base barely produces the format (Table 20).

**The reading the data support.**
- Learning the task format already instils following; the filter does not create it.
- Redraw teaches discounting. Its symmetric trade is exactly what a lowered deference bias would produce: +10.73 pp under wrong advice, −11.11 pp under right advice, net −0.19 (Table 27).
- §5.1 points the same way. Oppose produces *indifference* (−0.34, −0.43) rather than reversed reliance.
- This is close to the synthetic-opinion augmentation E itself cites (Wei et al., 2023, p.7).

**What E concedes, and what it still says.**
- E concedes part of this: "We cannot attribute all reliance on advice to the filter" (p.6).
- Its abstract is literally defensible. Filtering does make the suggestion predictive in the *data* (Table 4: advice right 70.07% after filtering). Keep versus Redraw does reduce the specific error.
- But the introduction (p.2) and conclusion (p.8) present §5.2 as transmission of a filter-created cue. Only one teacher qualified, and the opposite-direction teacher never reached a student (p.6).

**A second, smaller framing problem.** The operand-edit test is presented on p.6 inside "The student computes the error," as support for the advice students' execution rule. Its numbers, the order contrast toward the *favored* wrong proposal at 12.9–36.5 pp, come from the positional FIRST writers (Appendix F; D Appendix K). It does not test the advice students.

**Effect on my decision.** This flaw is why E's soundness is 3.5, not 4. It is also why its most original section cannot carry the paper.

## Strongest neglected finding

**The single-success contribution in T11 (Table 3, p.5; Table 14).**
- T11 redraws student displays on singles only, holding teacher acceptance fixed.
- This removes an estimated 7.4 pp of the 28.5 pp accuracy effect (V). Single-success intervals exclude zero in most cells.
- That is direct student-level evidence that *filtering without ties* transmits a learned positional cue. E's advice study tries to show exactly this and does not.

E descends from T11's Eq. for r but cites none of this evidence.

**Effect on my decision.** The central idea of E's second half has better support in the archive than in E. E is therefore held back more by curation than by a lack of observations.

## One tempting result to leave out

**The 139-list token-specific display pilot (E p.5; Table 18).**
- The subset was chosen after observing an order effect (Appendix C).
- Mean accuracy falls, and the pilot changes the prompt at multiple decisions.
- E itself says it neither isolates later decisions nor reproduces the original objective.

It displaces D's cleaner display-reversal result with its distractor control: 26.17 and 30.47 pp (D p.34, also E Appendix C). Cutting it costs nothing.

## Notes on the memos

- **Confirmed:**
  - The Remove/Keep counterexample.
  - The 1,764/90 misattribution.
  - The origin of the operand-edit numbers.
- **Overstated:**
  - The gradient-consistency "contradiction" is reconcilable. Coherence at j exceeds *later* tokens in all twelve initializations, while Qwen's j+1 exceeds j on Python (Table 13). Appendix B switches to OLMo and the norm ratio, which is a wording problem, not an inconsistency.
  - The "2,202 versus 2,196" ordering follows E's symmetric-then-opposed order and agrees with D Appendix H.
- **Not comparable:** R12's GenSelect effect versus E's 0.6 pp.

## The most compelling attainable next paper

**The sentence a reader should retain:**
> A verifier fixes which answers may be taught, not which context each answer is taught in; that pairing — set by tie rules or by which of a teacher's attempts pass — determines which wrong proposal a model follows, and the error is invisible in average accuracy and in every count that discards the prompt.

**Keep:**
- The heading construction (E Table 1), with correct SQL/APPS counts and problem-level denominators.
- The boundary-move test (E Table 2), with its failures.
- D's 2×2 table (D p.3) and the opposed-credit result.
- The prespecified HumanEval+/MBPP+ transfer (183 of 666 versus 0).
- The arithmetic specific-error result with its Next control.

**Restore to the main text:**
- Verified-demonstration inheritance across families (D p.5: +59.0 / −49.1 pp at similar overall accuracy).
- D's GenSelect display reversal with the distractor control.
- T11's single-success contribution as the evidence for filter transmission.

**Editorial changes, with no new observations needed:**
- Correct the p.2 counts.
- Move the operand test to the positional section.
- State in the abstract that Keep ≈ Remove, and recast Redraw as an augmentation that trades about 10 pp of errors each way.
- Cut the 139-list pilot.
- Report the matched-gradient null and the MATH/TACO failure as scope limits.

With these edits and no new experiments, E becomes roughly D plus the boundary test. I would then score it about 4 overall, level with D.

**The smallest discriminating test (requires new student training, not new teacher calls):**

- **Design.** Use OLMo 3.1 32B's recorded twelve-view factorial screen (Appendix D). For questions where the teacher succeeded under both right and wrong advice, the targets are the same executed correct traces either way. Build training sets with identical questions and traces whose retained suggestion is right at r = 0.3, 0.5 and 0.7, choosing only among displays where the teacher genuinely succeeded. Train five seeds per arm and measure S as in Table 5.
- **Outcome 1: S rises monotonically in r,** with S(0.3) below S(0.5) by roughly the Keep−Redraw margin. Then students track the association the filter creates, in both directions. E's §5.2 claim stands as stated, and E becomes the stronger submission: excitement 4.5, overall 4.
- **Outcome 2: S(0.3) ≈ S(0.5) < S(0.7) ≈ Remove.** Then training can suppress a pre-existing following prior but does not learn the filter's association. This matches Oppose's indifference in §5.1. §5.2 must be reframed as anti-sycophancy augmentation, and my order D > E stands.

## Main uncertainty

Three seeds for the program studies and five for the advice studies give little resolution on training variability. The cross-seed excess of 4.23 and 4.82 pp (Table 28) shows individual fits differ far more than their means. I am also uncertain whether a 70% versus 30% filter association is large enough to move student sensitivity detectably. The Follow/Oppose asymmetry suggests the r = 0.3 arm may sit at the same floor as Redraw. That would favour Outcome 2, but with some risk that a real effect goes undetected.
