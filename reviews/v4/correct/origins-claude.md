# Historical assessment of E against R01–R12 (main arguments only)

**Coverage.** I read the first eight pages of each manuscript. E's appendices A–F are cited for matched-gradient controls, wording controls and grading rules. I have not seen them, so claims that depend on them are deferred to the full-paper comparison.

**Lineage.** The drafts form three strands:

- **Tie assignment among verified targets:** R10 → R11 → R12 → E.
- **Which context accompanies a credited answer:** R09, R08, R07.
- **Continual learning and recovery:** R01–R06.

E sits in the first strand. Its non-tie filtering argument descends from R08.

## Entries

- **R12 — Does the tie rule decide where a solver upgrade pays off?**
  - Recover the full-denominator interaction I: 4.80–5.60 pp, with a preregistered Python confirmation (Table 3, p.4).
  - Recover the split into new passes and regressions (Fig. 2, p.5).
  - Recover the candid limit that exact copies supply about 4.31 pp of the roughly 5 pp effect (p.5).
  - The TabMWP REDRAW counterexample (81.42 → 65.25%, p.7) and the fallback at 33.24%, which beats every trained reader (p.6), are both valuable.
  - Table 2 (p.3) reprints R11's Table 1. It is not new evidence.

- **R11 — Same question as R10.** Substantive differences:
  - Math histories now use three seeds; GSM8K OLMo moves from 64.4 to 70.5 (Table 1, p.4).
  - Prospective forecasts on KaggleDBQA/WikiSQL reach a mean absolute error of 0.54 (p.5).
  - New BFCL/API-Bank transfer experiments (Table 2, p.6).
  - Eq. 4 shows why shuffling before verification still teaches a priority (p.6).
  - New HIDDEN and letter-mode experiments (p.7).
  - Worth recovering: EQUAL drops both-fail recovery from 6.7% to 0.1% (p.7). E never examines questions where both proposals fail.

- **R10 — Pages 1–4 match R11 except that math uses one seed.**
  - Differences: the Gemma forecast at one seed has a mean absolute error of 1.85 (Table 2, p.5), and there is an EQUAL table (Table 3, p.7).
  - Its fallback (76.4% / 44.4%) exceeds the share solved in both orders (p.6). That is an honest baseline worth keeping.
  - The one-seed panels are superseded.

- **R09 — Do successful demonstrations teach deference?**
  - Exchanging pairings cuts "follows both" by 56.6 pp on ALFWorld, while equal-mixture success moves only +0.7 (Table 2, p.4).
  - Recover the reweighting over the probability p that advice is correct (Eq. 4, p.5), which E reuses in Fig. 3.
  - Recover the solo comparison: after exchange, Qwen scores 66.04% with an OLMo draft versus 75.54% with no draft (p.5).
  - Discard the complementary-fit design in §5 (p.5).

- **R08 — What does the context of verified tool calls teach?**
  - Recover the fixed-margin 2×2 identity (p.2).
  - Recover the finding that verification alone inflates agreement to 66.90% against 49.44% expected (p.5). This is the direct ancestor of E's Eq. 5.
  - Recover the AdamW-state transfer (pp.4–5) and the legal-error cost of +17.38 pp, which reverses under translation (Table 2, p.6).
  - Discard the retrospective choice of collector and question, which the paper acknowledges but does not correct (pp.2–3).

- **R07 — What does replay pairing teach?**
  - Recover the preregistered held-out reserves and the traffic-skew stress test (pp.5–7).
  - Discard the register: "proving," "decisively," and padded citations (p.8).
  - It also says the pairings tie at "50.00% vs. 49.94%" (p.2), but 49.94 is Apart's List-only cell; Table 1 shows 50.00 for both under full assistance.

- **R06 — What can a collector teach a successor?**
  - The same optimized list changes accuracy by −9.75 pp at 1B and +3.94 pp at 7B (p.4).
  - Recover the equal-denotation substitution, which holds every judgment fixed (Table 2, p.6). It is the cleanest "two correct programs" lever in the history.

- **R05 — Which successes still warrant a weight update?**
  - A high call price removes the local gradient entirely (Thm. 1, p.2).
  - Recover the sequential control, which comes within half a point of joint fitting (Table 1, p.6).
  - Recover the component-replacement decomposition (Table 2, p.6) as a model of honest attribution.

- **R04 — How should search change as the learner changes?**
  - The interaction I(V) = 1 − 2w flips sign as skill improves (pp.2–3). This is structurally E's conditional-odds boundary.
  - Note that simple allocation rules match the adaptive policy (p.7).

- **R03 — How many corrections does a forgetful agent need?**
  - Direct accuracy is 26.6%, yet the agent needs only 0.097 corrections per visit against an anonymous optimum of 1.680 (Table 2, p.4).
  - Recover that optimal anonymous comparator.
  - Its disclosure of a LoRA configuration mismatch (p.2) is good practice.

- **R02 — Can practice restore a rule it cannot teach?**
  - Recover the exact ceiling for additive calibration: 49.9%, against 77.2% for a one-entry rule (Thm. 1, p.4; Fig. 2, p.5). It is the natural test for E's Redraw result (see below).

- **R01 — Can a continually trained model still take a correction?**
  - Unrelated lists cut new correction from 79.2% to 48.3% while defaults stay flat (p.3).
  - Relocating corrections first versus last under a fixed multiset costs 24.3 and 27.0 pp (p.4).
  - Recover the paired correction and resistance metrics F and R (Eq. 1, p.2), and the refusal to endorse unconditional deference (p.8).

## Judgments

**Largest stakes for NLP: the R10–R12 tie-assignment idea.** Selected model outputs are routine training material. R12 shows that a public selection corpus has positional skew: 57.02% versus 38.10% expected (p.3). R08's second-generation transmission (19 of 20 pairs, p.8) is more striking, but it rests on constructed map conventions.

**Strongest case as written: R12.** It has one question, a preregistered replication, full denominators, and a stated limit on what copying explains. It also reports baselines that beat its own systems. R11 is broader but more diffuse.

**Where E gains:**
- It makes a genuine prediction. The boundary in q is fixed before training and the sign reverses in five of six panels, with the APPS OLMo miss reported (Table 2, p.4).
- It separates one decision from its continuation and reports that the matched-gradient comparisons failed (p.3).
- It gives the first evidence beyond copying. Students compute a specific wrong value that appears nowhere as a literal, and the operand-change test confirms this (p.6). This closes the gap R12 left open (p.5 and pp.7–8).
- Eq. 5 extends the argument from ties to any verified selection.
- Failed predictions are reported plainly: Follow/Oppose and teacher direction (p.6).

**Where E loses:**
- The deployment consequence from R12 is gone.
- Headings and tags are more contrived than R12's FIRST/LAST rules.
- The public-data evidence shrinks to at most 0.6 pp (p.5), compared with R12's 22.00/15.25 pp.
- Six interventions in eight pages leave each one thin.
- The abstract foregrounds 2,106 four-flip successes without saying that this is about 37% of comparisons.
- Simple baselines beat the trained writers: 60.16% versus 57.32% (p.7), and the stronger solver alone wins on the full evaluation (p.4).

## Strongest counterexample to E's interpretation

E claims that filtering turns a random suggestion into a cue the student learns. Table 5 (p.7) cuts against this:

- **Remove, not Keep, gives Qwen the most reliance.** Its sensitivity is 22.54 against 19.23 for Keep, and its accuracy under wrong advice is lower (29.58 against 31.77).
- **The Keep–Redraw gap therefore looks like Redraw teaching discounting,** not Keep transmitting a filtered association. E concedes that Keep minus Remove includes zero (p.6), but the abstract does not.
- **Redraw's symmetric trade is what a global bias shift would produce.** It gains about 10 pp under wrong advice and loses about 10 under right advice, netting roughly zero (pp.6–7). That is what a lower overall deference bias would do.
- **Recommended test:** apply R02's additive-ceiling logic or R01's resistance metric before claiming transmission.
- **The student claim rests on one teacher.** Mistral's enrichment runs the other way (Table 4).

## Inconsistencies to verify in the appendices

1. **Four-flip counts do not add up (p.2).** The text gives 1,764 of 4,590 SQL and 90 of 1,152 APPS, which sums to 1,854. Table 1 gives 1,998 and 108, summing to 2,106. The 1,854 figure matches the exact-copy subset, so the two may have been conflated.
2. **Public GenSelect results need reconciling with R12.** E reports 753 ties at 57.1% versus 40.1% expected, with a ≤0.6 pp effect. R12 reports 8,706 ties at 57.02% versus 38.10%, with a 22/15 pp effect. E should state which intervention differs and why.
3. **The BIRD conflict count changed.** E uses 460; R10–R12 used 457. E should name the proposal sources.
4. **APPS OLMo shows a free-versus-Answer gap (Table 1).** Free generation scores 21.6 against 31.0 with a forced heading. E should check how often the writer actually emits the heading.
5. **Shared evaluation sets are not independent replications.** Spider and BIRD development conflicts recur in R10–R12 and E, and R10 and R11 re-estimate the same math study. Treat agreement across these drafts as repeated measurement only.
