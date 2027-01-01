# Historical assessment of E against nine earlier manuscripts (pages 1–8 only)

**Scope.** This assessment uses only the first eight pages of each draft. I do not assess claims in E that depend on its appendices (A–F). The nine earlier IDs fall into three lines of work:

- **Pairing and coupling in evaluation:** C, A, P06, P07.
- **Tie and label conventions in preference data:** P05, P04.
- **Budgeted regression audits:** P02, P03, P01.

Only P05 and P04 are direct intellectual ancestors of E.

## Earlier manuscripts

**C.** *Question:* if answers, labels and display frequencies are fixed, does reassigning opponents still permit any ranking of reward models?
- **Recover** the pairing of score-aware possibility with uniform-draw frequency. All 13! GPQA orders are attainable (p.3), yet the runner-up wins only with probability 1.41×10⁻⁶ under uniform reassignment (p.5, Fig. 4 p.6).
- **Discard** the duplicated "three questions" paragraph (pp.1–2).

**A.** Same study as C. Pages 1–7 look the same apart from a cleaned introduction.
- **Substantive difference:** §8–9 (pp.7–8) follow the ranking change into best-of-32 selection. On IFEval the winner differs 25.6% of the time, and outcomes differ on 6.9% of held-out rows. These sections also test whether the best budget transfers.
- **Recover** §8.
- **Treat cautiously** the MBPP+ four-model reversal (Table 3). That subgroup was chosen after inspecting all five tasks (p.8).

**P06.** *Question:* with every row's pairing distribution fixed, how far can shared randomness move the winner?
- This is the tightest argument in the group. It gives an attained maximum (83.69%) with a certificate, plus the forced cost that every win is by one decision and every loss by at least 325 (pp.3–4).
- It reports failures candidly (6 of 10 panels, Table 2, p.4) and offers a constructive remedy: independence of every four rows (p.5).
- **Recover** the grade-substitution control. None of 17 substitutions yields a majority (p.4).

**P07.** Same one-coin construction, moved to multiple-choice option shuffles and driven by the target model's answer frequencies rather than grades.
- **Substantive addition:** an exact test that needs no answer key, built from two fresh shuffles per question. It has 99.94% power on MMLU-B but only 4.69% when run with an outside model (Table 2, p.6). Proposition 1 adds a result on unflagged wins.
- The target model was designated after a grade-based pilot on three of the benchmarks (p.3). The eight rows of Table 1 are therefore related conditions, not replications.

**P05.** *Question:* can breaking score ties by list order teach a model an order it never sees?
- Pooled strict accuracy moves −0.12 pp, while the two strata move +4.12 and −4.76 (p.3).
- Subtracting paired policies recovers 112 of 120 source relations, against 60 from a single policy (Table 3, p.4).
- The prespecified direction transfers to Arena and AlpacaEval (Table 4, p.5).
- **Recover** the disclosed failed initial test (p.2) and the paired-difference estimator.

**P04.** *Question:* can released policies reveal which label they were trained on?
- It attributes 2,856 of 2,859 disagreements (Table 1, p.2).
- It finds a public HelpSteer conversion whose "chosen" answer is never rated higher (Table 5, p.5).
- It shows a contamination-driven ranking swing that disappears on prompts absent from both training files (Table 4, p.4).
- **Recover** the shortest-answer baseline, which nearly matches the policy (9.06 vs 9.08, Table 7, p.6). It is the kind of self-deflating control E should adopt.

**P02.** *Question:* how many rounds does a budgeted regression audit need under the (m∨1)²/N normalization?
- Four rounds suffice asymptotically, with a finite certificate at n = 50,000 (Theorem 6, p.4).
- The durable contribution is the deletion-correction estimator (Prop. 5).

**P03.** Revision of P02 that switches to a pointwise ratio against sum-quota sampling.
- **Substantive difference:** P03 concedes that under P02's criterion, three batches already come within 0.47% of sequential at this size (p.5). The finite four-batch case now rests on the new loss.
- It adds a prospective XNLI arm and the Dense counterexample, which has 129× the error on a single regression (p.6).
- The DBpedia opener and the timing result (13.5 batches saved, about 1.1% of wall time) are carried over from P02. They are not independent evidence.

**P01.** *Question:* the logged grade reveals one side per case; when should you buy the other?
- **Recover** the BoolQ opener: 139 fixes against 157 breaks behind a 0.55-point drop (p.1). This is the motif E now relies on.
- The empirical claim (4.89 → 2.84 pp) is not supported within the visible pages.

## Synthesis

**Largest-stakes earlier idea: P05.** Every preference dataset must resolve ties, the convention is rarely recorded, and P05 shows it can shift agreement with human votes while leaving pooled accuracy unchanged. E generalizes this to supervised training on verified outputs, which is arguably the more widespread practice.

**Strongest case as written: P04.** It works on real released models, attributes labels almost deterministically, includes a negative-control policy (the PRM column, Table 6), and deflates its own headline with the length baseline. P06 is technically tighter but has less direct NLP consequence. The best earlier idea (P05) and the best earlier manuscript (P04) are therefore different documents.

**Where E gains:**
- Cleaner causal identification. The Follow/Oppose arms share identical minibatches and target tokens (pp.5–6). Keep, Redraw and Remove share questions, displays and targets (p.6).
- A genuine prespecified test. Moving the boundary by changing q (Table 2, p.4) passes in five of six panels.
- A specific-wrong-result metric that excludes copying, plus the operand-change check (p.6).
- An explicit cost with a break-even point (Fig. 3, p.8).

**Where E loses:**
- Every central manipulation is constructed: headings, tags and scripted advice (Limitations, p.8). P05 and P04 start from real artifacts.
- E's one observational check (GenSelect) is near-null, at most 0.6 pp (p.5). Its follow-up is a selected pilot.
- The two halves are loosely joined. §2–4 concern credit among correct answers; §5–6 concern cue reliability created by selection. §5.2 explicitly removes ties.
- Practical value is limited. The stronger solver alone beats the writers (p.4), and executing the stronger proposer's expression beats both students (p.7).
- §3's counting argument explains less mechanism than P05's loss-tilt analysis (Eqs. 7–8).

## Strongest counterexample to E's preferred interpretation

The counterexample is in Table 5 (p.7). Remove, which trains with no suggestion at all, is as sensitive to advice as Keep:
- Qwen: S = 22.54 under Remove versus 19.23 under Keep.
- OLMo: 14.96 under Remove versus 18.25 under Keep.
- The Keep-minus-Remove intervals include zero (p.6).

§5.1 points the same way. Oppose produced near-zero sensitivity rather than reversed sensitivity (p.6). Together these suggest a simpler reading: advice-following is already present at baseline, and Redraw works as an anti-sycophancy augmentation, much like Wei et al. (2023).

Eq. 5 and Table 4 do show that filtering makes the suggestion predictive in the training data. The student evidence, however, supports only "randomizing after selection reduces reliance," not "the filter teaches reliance." Either reframe the claim or add a condition in which Keep exceeds Remove.

A related caution applies to Table 3. After position j each program has a single successor, so reweighting there changes only the prefix mass, not the next-token distribution (Eq. 2, §3.1). The near-zero j+1 and "Later" effects are therefore partly structural. "Over a hundred opposing tokens fail to reverse it" should not be read as early decisions dominating long continuations. Your matched-gradient comparisons also fail to establish an advantage for j (p.3); make that more prominent.

## Inconsistencies to verify in the appendices

1. **SQL/APPS split (p.2).** "1,764 of 4,590 SQL … 90 of 1,152 on APPS" sums to 1,854, which is the exact-copy subset, not the 2,106 successes. Table 1 implies 1,998 SQL and 108 APPS.
2. **Table 1, APPS·OLMo.** Free generation is 21.6 against 31.0 with the Answer heading forced, while every other row agrees within 0.5. Check the heading frequencies and malformed outputs.
3. **Operand test (p.6).** It reports an "order contrast" for a manipulation of advice. Confirm which statistic Appendix F actually computes.
4. **Denominators.**
   - The four-flip headline pools seeds and histories. Give problem-level counts, as you already do for the unaided-success event (456 of 957).
   - The advice results condition on 924 of 8,029 problems. On the broader sample the changes are only −0.16 and +0.63 pp (p.7).
   - Table 2 uses five seeds; the other training experiments use three. State this explicitly.
5. **Teacher controls.** Appendix D reports profiles for four models; Table 4 shows two. Reconcile which teachers entered the prespecified qualification rule.
