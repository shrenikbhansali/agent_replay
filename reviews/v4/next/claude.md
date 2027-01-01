# Recommendation for the next iteration of Paper 1

## 1. Which paper, which question

**Pursue a selection paper, the successor to E, built around one decisive experiment. Keep D's successor as the pre-committed fallback.**

The strongest alternative is D plus E's moving-boundary test. It is nearly ready and the reviewers rate its soundness highest. Its ceiling is low, though. Its strongest evidence is copying: 1,854 of the 2,106 heading flips are exact reproductions, and in R12 exact copies account for 4.31 of roughly 5 pp. It also rests on credit assignments no practitioner makes. The selection idea applies to every rejection-sampling pipeline: verification makes a context cue predictive of correctness, without ties, and the teacher determines the sign. That idea could change how people audit verified data.

The selection idea's current evidence does not support it:
- Keep minus Redraw (13.25 and 14.06 pp) is also what suppression would produce.
- Remove falls on both sides of Keep: 22.54 vs 19.23 for Qwen, 14.96 vs 18.25 for OLMo. Both intervals span zero.

**The unresolved causal question:** When verification makes a cue predictive, does the student learn that association's sign and strength? Or does any decorrelated cue simply suppress a following disposition that task training already installs?

**The advisory experiment is not a distraction.** It is the only evidence without ties, and the only thing that lifts the paper above position bias. In its two-arm form, however, it cannot answer the question. The Follow/Oppose tie study (§5.1) is a distraction: it restates tie credit in arithmetic. Move it to the appendix.

**Old evidence to bring back:**
- **T11's single-success contribution.** It is 7.4 of 28.5 pp, with teacher acceptance held fixed. This is the best existing student-level evidence that filtering transmits a cue without ties.
- **D's 2×2 table**, in compact form.
- **Figure 1**, with corrected counts (1,998/4,590 SQL, 108/1,152 APPS) and the word "greedy" in the abstract.
- **The cross-seed excess:** 4.23 and 4.82 pp with advice, vs 0.53 and 0.74 without.
- **R12's baseline discipline:** report absolute accuracy, the stronger proposer (60.16%), and the 16.17-point TabMWP cost of Redraw.
- **D's display reversal with its distractor control**, in place of the 139-list pilot.

Present the moving boundary as a directional result only. Its sign equals that of q+ρ−1, so additive cue strength and normalized odds predict the same boundary.

**Treatment of the new exchange counts:** one sentence in the fallback paper, with details in an appendix.
- At j, the exchange redirects generation to the other program: 6,905 of 7,002 unequal pairs.
- At j+1, it destroys the sole success: 4,524 of 7,002 pairs end with both orders failing. Across all pairs, 4,606 of 11,484 change exactly one grade.

These counts are retrospective and concern inference only. They are conditioned on order-dependent pairs and reuse the same 957 problems. They say nothing about training influence and are not a replication. Their value is in removing a misreading of the low j+1 swap rate.

## 2. Decisive experiment: a reliability dose–response on a teacher-indifferent pool

**Why the new masks matter.** By arithmetic from Table 4's rates over 7,092 displays per endorsement (approximate):
- OLMo has about 6,929 successes under right advice and about 2,960 under wrong advice. Its 2,960 both-endorsement successes therefore imply it almost never succeeds under wrong advice alone.
- Mistral is the reverse: roughly 1,783 displays succeed only under wrong advice, and about 18 only under right advice.

The logged association therefore lives almost entirely in *discriminating* displays, and these are the harder ones. In OLMo's Keep set, every retained wrong-advice example is an easy display. **Keep confounds cue reliability with difficulty.** Every Keep-versus-Redraw comparison inherits this confound, including a naive replication with the negative teacher.

**Design.**
- **Pool.** Use displays on which both teachers succeed under both endorsements, after overlap removal. By inclusion–exclusion this covers at least 1,153 questions (1,268 + 1,658 − 1,773). On this pool, the verified target is the same whatever the endorsement or teacher. Endorsements can therefore be assigned freely without breaking the collection rule.
- **Displays.** One display per question per seed, identical across all arms.
- **Reliability arms.** Set retained reliability r ∈ {0.1, 0.3, 0.5, 0.7, 0.9}.
  - Assign by stratified randomization, with strata for question length and the teacher's no-advice correctness.
  - Balance the endorsed letter and endorsed slot within each arm, independently of correctness.
- **Anchor arms.** Replace Remove as the anchor with a **Mention** arm: "The label X is used above." This keeps the sentence and its position but carries no endorsement. Remove falls back to secondary status because the cue is out of distribution at test, so its S partly measures novelty.
- **Scale.** Both student families. Ten seeds for 0.3, 0.5, 0.7 and Mention; five for the tails and Remove. About 110 fits with the frozen optimizer.

**What each account predicts.** Pure existing susceptibility predicts S flat in r. E already contradicts this, so the live contest is between the other two.

| Account | Low r (0.1–0.3) | 0.5 | High r (0.7–0.9) vs Mention |
|---|---|---|---|
| Existing susceptibility | ≈ Mention | ≈ Mention | ≈ Mention |
| Suppression | floor ≥ 0 | below Mention | ≈ Mention (saturates) |
| Directional learning | **S(0.1) < 0**; accuracy under right advice falls below no-advice accuracy | intermediate | **S(0.9) > Mention** |

**Statistics.**
- **Unit of replication:** the training seed, paired across arms through shared initialization and data order. Questions are nested within task, views stay together, and tasks get equal weight.
- **Intervals:** a paired hierarchical bootstrap with 10,000 draws, plus a t-interval on per-seed effects, because bootstrapping ten seeds is coarse.
- **Primary family:** three contrasts per student family, two families, at 99.167% coverage.
  - D1 = S(0.7) − S(0.3)
  - D2 = S(0.9) − S(Mention)
  - D3 = the sign of S(0.1)
- **Flatness claims** require a 90% interval inside ±4 pp.

**Adverse evidence, prespecified:**
- No-advice accuracy or format validity differs across arms by more than 2 pp.
- The effect disappears under the paraphrase.
- The final wrong number moves but the full wrong trace does not.

**Evaluation bank.** Do not use the 924-conflict bank for the decisive test; report it only for continuity. Seal a new bank before training:
- A new proposer pair (Mistral 24B and Granite 8B) writes expressions for GSM8K test items outside the 247, the TabMWP test split (the old bank used dev), and MATH numeric problems.
- Apply the same literal filter.
- Minimum coverage: two student families and three benchmarks, at least one of them not GSM8K-like.

**Where the proposed alternatives mislead:**
- **30/50/70 on the Keep pool** assigns wrong advice to displays the teacher never passed. That makes it a controlled manipulation, and it keeps the difficulty coupling.
- **The negative teacher as logged** retains at r ≈ 0.42. If its slope matches OLMo's, the expected effect is about −5 pp, roughly the half-width of E's intervals, so a null would be uninformative. Mistral's sign also depends on wording: −21.02 for the original phrasing, −8.62 for the paraphrase. ("Another reader" even flips OLMo's sign.)

**Which claims are controlled and which realistic.** The dose–response is controlled: the experimenter sets reliability. Realistic claims need a real collection rule, OLMo or Mistral teachers, an OLMo student, and the fresh bank. Qwen students replicate controlled effects only.

**High-upside secondary study, run in parallel: the realistic negative teacher.** Register it prospectively, separate from the stopped branch, with the original wording fixed.
- **Collection rule:** drop questions the teacher solves in all eight views (ordinary hard-example filtering), then keep its successes. The masks predict post-filter reliability near 0 for Mistral and near 1 for OLMo.
- **Gate:** at least 500 retained examples after overlap removal, counted from the masks before any training.
- **Arms, on each teacher's retained set:** Keep, Redraw-0.5, and Redraw at Keep's own reliability assigned independently of the teacher. The last arm isolates reliability from teacher-specific question structure.
- **Forecast:** before unblinding, predict the size of each Keep effect from the primary dose curve.
- **Confirmation** requires a negative Mistral Keep effect and a positive OLMo Keep effect, in both families.

## 3. A consequential test beyond copying: hinted rationale distillation

The real analogue of this setup is STaR-style hinting, where a user or the pipeline supplies a claimed answer and the teacher writes a rationale that is kept only if correct. No proposals are shown, so there is nothing to copy. The student must derive the wrong number itself.

**Recipe.**
1. On disjoint GSM8K-train and MATH problems, prompt each teacher with "I got H." The hint H is right half the time. Wrong hints are real incorrect final answers from an independent model, and none appears as a literal in the question.
2. Keep rationales whose final answer verifies. Discard any rationale that states H or mentions the user, so targets stay coherent when the hint is redrawn.
3. Train Keep, Redraw and Mention students on identical rationales.
4. Test on a sealed bank with natural wrong hints. Score how often the student's own derivation ends at the hinted wrong value. Separately, flag derivations whose stated steps re-execute to a different value: these indicate motivated reasoning rather than error.

**Falsification.** The claim fails if Keep minus Redraw sensitivity falls inside ±3 pp at 90% while the letter-task effect replicates. Then the effect is confined to constrained choice, and the paper may not claim consequences for rationale distillation. The claim also fails if Mistral-derived students do not show the opposite sign to OLMo-derived ones.

**Main-text outline (positive case).**
1. The puzzle in Figure 1, corrected, and the thesis: verification fixes which targets survive, not the contexts they are paired with.
2. Two identities: the loss decomposition, and the selection formula (Eq. 5) as an audit quantity.
3. Ties, kept brief: the heading result, D's 2×2, and the boundary as a directional result.
4. No ties: the dose–response, the teacher reversal, and T11's single-success contribution.
5. The consequence: hinted rationales.
6. What averages hide: the symmetric trade, the cross-seed excess, and R12-style baselines.
7. An audit recipe: log acceptance under both cue values; randomize the cue after acceptance to test dependence.

**Decision rule.**
- **Positive** (D1 > 0 and D2 > 0; S(0.1) < 0; the realistic teacher signs reverse; the rationale effect is at least 5 pp): write the selection paper above.
- **Null or suppression** (the upper half is flat within ±4 pp, with no reversal): write D's successor. Recast the advice study as "randomizing cues after verification is anti-sycophancy augmentation with a symmetric cost," together with T11's single-success result.
- **Mixed** (directional on letters but null on rationales, or only the lower half moves): write the selection paper with its claims narrowed to constrained choice, aimed at main conference rather than oral.

**What would change my view.** Oral potential requires the directional signature, meaning a sign reversal at low r, plus the realistic teacher reversal in both families on the fresh bank. Outstanding Paper additionally requires two things: the rationale consequence, and a forecast of the student's sign and magnitude made from teacher masks before training that holds up. Even then, several gaps remain:
- No estimate of how strong cue–correctness associations are in real collections. The only observational signal is GenSelect's 57.1% vs 40.1% positional skew.
- No human users; all advice is scripted.
- Students no larger than 8B.
- Supervised fine-tuning only, no RL.
- Greedy decoding only. Sampled evaluation of archived adapters, if they are saved, would close this cheaply without new training.
