# Historical assessment of E and its earlier drafts (first eight pages of each)

**Scope.** This assessment rests only on pages 1–8 of each draft. Claims that depend on appendices are flagged below rather than resolved.

Several results reappear unchanged across drafts:

- E Table 1 is the same as Table 4 in D, T03 and B.
- E Table 3 reuses D/T03 §3.
- T08–T11 share the same Table 1.

Each of these is one measurement reported several times, not a replication.

## Entries

**T01.** *Question:* can tie-breaking reverse where a solver upgrade helps most?
- *Recover:* the "missing bit" argument (p. 4, Table 2). On 1,594 matched cases, the logs agree on every grade yet the two readers require opposite allocations. This is still your sharpest demonstration that conventional logs discard the decisive information.
- *Discard:* the allocation and sequential-audit framing (pp. 4–5). It is far from the NLP question, and TabMWP does not reverse (p. 3).

**T02.** *Question:* does the assignment of credit on ties decide which wrong program a model copies on problems it can solve alone? Result: 665 versus 0 on BIRD+Spider (pp. 3–4).
- *Recover:*
  - the EQUAL cyclic-seed control (p. 3);
  - the covariance identity (Eq. 2, p. 2), which states E §3.1 more generally;
  - the finding that returning the preferred proposal beats the writer in five of six comparisons (p. 5).
- *Discard:* the oracle-ordering ceiling (pp. 4–5).

**B.** This is the one-token program paper. The inference token exchange (98.6% versus 5.1%, p. 5) first appears here. Table 5 is a one-seed pilot, and it concedes that Draw wins five of six panels (pp. 6–7).

**T03.** The first eight pages largely match B. The substantive differences are:
- the 2×2 ALL×OPPOSED table for OLMo/APPS (p. 3: +68.6/+67.7/−52.8/−68.6);
- a symmetric-writer redirection control (p. 5: 2,196 versus 2,202), which correctly limits what the exchange can show;
- a three-seed utility table (p. 7).

*Recover:* the 2×2 table, which E no longer shows.

**D.** This expands B. It drops the inference exchange and adds:
- arithmetic writing (Table 3, p. 5);
- cross-family inheritance (p. 5);
- GenSelect display reversal (p. 7).

*Recover:* the distractor-reduction control. On reduced lists the gap changes by only −2.9 and −0.3, against 23.3 and 30.2 on full lists (p. 7). E's 139-list pilot (p. 5) lacks any such control.

**T04.** *Question:* can correct solutions teach a specific error even when no intermediate step is written?
- *Recover:* the one-operation WORK/DIRECT contrast: 28.8–77.5 pp under WORK versus within 0.5 of zero under DIRECT (pp. 3–4). It is your cleanest evidence that no printed subtotal is needed, and E drops it.
- Also notable:
  - the heading design first appears here (p. 5);
  - the answer filter admitted 818 of 6,624 drafts carrying the wrong calculation (p. 7).

**T05.** This is a single-fit lettering draft. It is useful mainly as a caution:
- the matched effect R was 9.7–21.5 pp with six of six passing (p. 3);
- after three fits, R fell to 5.2–15.6 with four of six passing (T06 p. 4).

*Discard* its headline numbers.

**T06.** It adds the three-sign balance argument (pp. 4–5). In its first-fit balance table only OLMo reverses (Table 3).
- *Recover:* the null result (p. 6). An unadapted Mistral teacher writing its own steps transfers nothing reliable.

**T07.** The framing matches T08, but the §5 numbers differ from T04, T05, T06 and T08:

| Quantity | T07 | T04/T05/T06/T08 |
|---|---|---|
| C range | 18.5–44.5 | 20.7–45.4 |
| Complete reversals | 231 of 2,510 | 705 of 7,530 |
| ASDiv | 99.1/11.8 | 97.9/24.2 |
| Matched practice | 36.8–40.2 | 25.4–30.7 |

It also lacks the balance section. Treat T07 as superseded.

**T08.** This is the anonymous two-generation submission. Page 1 says the wrong result "appears nowhere in the input". The conclusion counts only ties (p. 8).

**T09.** These pages look the same as T08 except for two changes:
- the literal-only correction on p. 1;
- a new conclusion sentence, "Check ties and single successes separately…" (p. 8). This is the germ of E §5.2.

**T10.** Pages 1–8 look the same as T09 apart from renumbered tables and appendices.

**T11.** This restructures the two-round paper and adds three things:
- *Single-success filter asymmetry:* 73.3% versus 39.8% acceptance, with the formula for r (p. 3).
- *Factorial redraw of ties versus singles* (p. 4). The stronger prediction fails, and T11 says so.
- *A corrected magnitude claim:* averaged per fit, the shuffle reduces the effect from 28.5 to 4.4, not to 1.3 (p. 4).

## Synthesis

**Largest stakes.** T11's single-success mechanism (p. 3; anticipated in T09 p. 8) has the largest stakes for NLP. It means rejection-sampling pipelines can manufacture a predictive cue without any tie and without any collector discretion. That matters far more widely than arbitrary tie conventions. E §5.2 is its descendant, generalized to user advice.

**Strongest case as written.** T03 makes the strongest case.
- Its claim is narrow.
- The 2×2 table isolates the first-difference assignment.
- The external test used new solver families and new tasks and was fixed in advance (p. 4).
- The symmetric control keeps the inference-exchange claim honest.

Its weakness is that these pages omit the matched-update null that T04 (p. 5) and E (p. 4) report. As written, T03 therefore overstates what "one token" means. T11 is a close second.

**Where E gains.**
- *Tag/ρ boundary shift* (pp. 3–4, Table 2). This is a genuinely new, prespecified prediction. It separates a conditional-odds account from the alternative that the first decision always wins. Its failures are reported: one APPS seed at −5.73, no equivalence in effect size, and a 23.17 pp gap on Spider/OLMo.
- *Honest update-size caveat* (p. 4), which T03 lacked.
- *Keep/Redraw/Remove with fixed traces* (pp. 5–6).
- *Cost-symmetry accounting* (§6 and Figure 3).
- *Bypass baseline* (p. 7: 60.16% versus 57.32%).

**Where E loses.**
- It omits the two-generation chain and the control matched at both transitions (T10/T11).
- It omits the WORK/DIRECT test (T04).
- The three-sign audit argument (T06–T11) shrinks to advice in §8.
- It omits the GenSelect distractor control (D).
- E joins two studies under one title. The program half is, by E's own admission, mostly a change in what gets copied (p. 2). The student test in the advice half has only one qualifying teacher (p. 6). The negative-selection teacher never reaches a student.

## Strongest counterexample to E's preferred reading

Table 5 (p. 7) contains it.

- Removing suggestions from training gives Qwen a *higher* S than Keeping them (22.54 versus 19.23). It also gives a higher rate of the specific error (29.29 versus 26.06).
- For OLMo, Remove and Keep are close (14.96 versus 18.25), and the Keep−Remove intervals include zero.

If the filter-induced association were what teaches reliance, Remove should fall well below Keep. It does not. The Keep–Redraw gap is therefore better read as Redraw actively training indifference, much like synthetic-opinion training (Wei et al., 2023), not as Keep transmitting the filter's cue.

Section 5.1 points the same way: Oppose shows almost no sensitivity while Follow shows a large effect, against your stated prediction. E acknowledges part of this (p. 6), but the abstract and §6 still frame the result as the cost of randomizing after verification.

## Inconsistencies to verify in the appendices

1. **SQL/APPS counts (E p. 2).** "1,764 of 4,590 SQL comparisons versus 90 of 1,152 on APPS" is presented as the frequency of the pattern. These figures sum to 1,854, which is the exact-copy subset in D (p. 6). Table 1 implies 1,998 SQL and 108 APPS successes.
2. **Operand edit (E p. 6).** The 236-question operand edit (12.9–36.5 pp) is reported as a test of the advice students' interpretation. The identical numbers appear in T08–T10 (p. 6) for the one-token positional writers, where they were likewise an order contrast. Confirm which models Appendix F uses.
3. **Gradient consistency (E p. 4).** The text says the gradient at j is "more consistent … in all twelve comparisons", then says Qwen's next token is "even more consistent" on Python. These cannot both hold as worded.
4. **Inference exchange order (E p. 4).** "2,202 versus 2,196" reverses T03's order (OPPOSED 2,196, symmetric 2,202).
5. **Shuffle magnitude.** The "28.5 to 1.3" figure in T08–T10 (p. 2) conflicts with T11's per-fit 4.4 (p. 4). Any reuse should cite the per-fit measure.
6. **T07 Section 5.** T07's §5 numbers diverge from every other draft (see the T07 entry). Confirm which run the appendices treat as canonical.
