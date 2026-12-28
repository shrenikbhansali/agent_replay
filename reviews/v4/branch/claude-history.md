# Review memo: tie-breaking credit and the first-difference token, assessed across draft-1, draft-2, draft-3 and the submission

## ACL assessment

Dear authors,

The question in this project that I most want answered is this one. When a verifier accepts several answers, the collector's choice among them is an invisible training signal. Does that signal, as produced by the tie conventions real pipelines already use, shape what models do later? Can we predict which feature of the input it attaches to: position, source name, length, heading? Anyone building best-of-N fine-tuning data, generative selectors or rejection-sampled training data would care, because they make this choice daily and usually never log it.

The submission answers a narrower and cleaner question. Suppose the convention is extreme and constructed: the first or last passing program always wins. Which token of the training target carries the preference? The answer is the first token where the two accepted programs diverge. Credit at that one position, about 0.3–1.8% of supervised tokens, reverses which display order makes the writer copy a failing program on new problems, even when every later token is credited the other way.

The turn that best explains the history is a measurement in the first draft. Most of the learned effect came from outputs that exactly reproduce a proposal. Once the "reader" was understood as something that commits to a proposal and then copies it, a one-token account became both natural and testable. Meanwhile the evidence about real-world conventions failed its causal checks and was correctly dropped. The work is therefore both stronger and smaller.

I would pursue the submission's mechanism, used as an instrument for the larger question. The sentence I hope a colleague remembers: *when two correct answers tie, the preference the model learns lives at the single token where they first diverge; everything after it teaches the model to finish what it started.* Two parts of that sentence are earned today. It holds for display slot under constructed conventions, with writers that mostly copy. It is not yet earned for real pipelines or for other features.

**What the history changed in my first read.** On a standalone read I judged this a careful, well-controlled mechanism paper whose practical stakes were unclear. The history sharpened that judgment in three places.

- Earlier drafts did contain evidence of real conventions (draft-1 p3, p17). Its absence now is a correct retreat, not an oversight. But it leaves the paper's own Limitations line, "prevalence… remains unknown" (submission p7), as the central open issue.
- Every draft finds that a simple solver-priority fallback beats the trained writer. The submission softens this to "competitive" (p6).
- The draft-1 copy decomposition explains why the submission's single-token exchange works so well.

**Ratings (submission alone).**
- Soundness: 4.
- Excitement: 3.
- Overall: 3.5, borderline Main Conference.

Excitement is the limiting judgment. It would move with one demonstration that a tie convention already present in public or production data (not constructed) creates a branch-point preference that predicts errors. A second route would be showing that the paper's quantitative prediction for tags (below) extends to another feature.

## Significance and similarity

**Who would use this.** Teams that build supervised targets from verifier-filtered candidates would use it, for example aggregation fine-tuning or generative selection, which the paper cites as motivation (p7). The decision it informs is narrow but real. Do not audit tie rules by counting how often each answer received credit. Inspect the alternatives available at the branching prefix. Section 6 makes this concrete: the heading experiment holds every token marginal fixed yet flips all four grades in 2,106 of 5,742 combinations (p6, Table 4).

The do-nothing alternative is strong. In Table 5 (p7), the "Check" column is a fixed solver priority plus visible execution. It beats the best trained arm in every panel. My retrospective subtraction from Table 5 gives margins of 1.5, 7.5, 0.6, 6.1, 7.9 and 8.3 points. Check uses the better of two priorities chosen on the evaluation set, so it is privileged. Section 4 likewise shows that returning Mistral's proposal (73.6%) beats Qwen with suggestions (69.7%) and alone (72.6%) (p5). The paper studies a component one should often not deploy. Its value is explanatory, not as a method.

**Closest work.** I subtracted the overlap with the closest work described in the PDFs:
- Ren et al. 2026 (critical-branch preference optimization) already uses the first difference as a training lever.
- Lin et al. 2024 identify consequential tokens.
- Qi et al. 2024 show that early tokens dominate safety alignment.

What remains new is threefold:
- The branch token is the *only* position where the two displays' losses oppose at a shared normalizer (Eq. 2, p2).
- This position wins a direct contest against about 30–110 opposing later tokens (Fig. 2; Table 9, p15).
- The consequence appears as *which wrong program is copied* on unseen problems.

I could not verify any of these citations. Several are 2026 arXiv identifiers I cannot check.

**Reuse across manuscripts.** Material shared across these drafts is not novelty. BIRD and LiveCodeBench cohorts, the Spider and BIRD development sets, and the solver pairs recur from draft-1 through draft-3. The submission says so ("development cohorts we studied earlier," p3).

**The implication the closest work leaves open.** The paper's Eq. 1 and draft-3's covariance identity (draft-3.pdf p2, Eq. 2) imply that any feature correlated with the tie choice can be learned at the branch point. Examples are a shorter answer, a named source, or the first correct sample in rejection sampling. The PDFs test slot and heading. They test labels only outside the submission (draft-1 p7; draft-3 p6–7).

## Evolution across drafts

Draft-1 asked whether a tie rule decides where a future solver upgrade pays off. It also checked public data for conventions. Its exact-copy decomposition showed the effect was mostly copying.

Draft-2 turned the same intervention into a question about evaluation logs. Readers matched on every old grade can still require opposite upgrade decisions, and the missing information is exactly one bit per ambiguous question.

Draft-3 recentred on a single behavioural event: both writers solve a problem alone, then fail in opposite, predictable orders. It added a frozen test on public BIRD and Spider, plus ordering policies.

The submission asks which token creates that event.

| File | Location | Distinctive contribution | Fate in submission.pdf |
|---|---|---|---|
| draft-1.pdf | p3–5, Tables 2–3; p3 GenSelect audit; p17 Table 17 | Upgrade gains 4.80–5.60 pp more in training-favoured slot (prospective LCB test). Regressions are transmitted too. Exact copies carry ~4.31 of ~5 pp. GenSelect earliest-passer 57.02% vs 38.10% uniform. UltraFeedback first-max 7,280/7,289. Shuffling costs 16.17 pp on capped TabMWP | Upgrade study and public audits dropped (checked pp10–31). Copying logic survives as Section 5 exchange (p5). Shuffle remedy reappears as Draw (p6–7) |
| draft-2.pdf | p1–5, Tables 1–3; p24–25 Tables 23–24 | Markdown/XML format × position intervention. Readers matched on old logs reverse allocations (11.64 vs −9.94 pp). Missing bit; joint interaction is 86.8–97.5% of the difference. Sequential audit uses 6–25% of solver calls | Allocation and audit dropped. The interaction idea is transformed into the heading experiment, where marginals match but associations differ (p5–6; App. G p22–24) |
| draft-3.pdf | p3–4 Table 1; p20 Table 23; p4–5 ceiling; p5–6 Table 3 | Six-response P/R event: 665 vs 0 on public BIRD/Spider. Ordering ceiling V−U. Inferring the convention from 32 ungraded calls. Retrying unaided costs 18.90 pp on TabMWP | P/R event becomes the core metric (Table 1, p4; Table 12, p16). Ordering, inference, retry and log-certification bounds dropped; one sentence survives (p6) |

The three drafts are sequential, as given in the task. I infer nothing about authorship.

**Coverage.** I examined:
- submission.pdf pp1–31: text throughout, plus page images pp1–8.
- draft-1.pdf pp1–18, draft-2.pdf pp1–27 and draft-3.pdf pp1–22: extracted text only.

Gaps:
- Draft figures (draft-1 Figs 1–3, draft-2 Figs 1–3, draft-3 Figs 1–2) and submission Figs 3–4 (p23) were available only as extracted text, so I did not inspect their visual content.
- Some table extractions are garbled. Where I relied on them I cross-checked the numbers against the prose.

## Gains and losses

I compare the submission with draft-3, the strongest earlier paper, on the same criteria.

**Claims that got stronger under better controls.**
- *Specificity.* Draft-3 had only an EQUAL-seed control (draft-3 p3, Table 8). The submission adds NEXT, LATER and OPPOSED. Paired events collapse from 1,034 to 2 (NEXT) and 8 (LATER), with zero mirrors (Table 1, p4).
- *The 2×2 table.* I re-derived the APPS·OLMo 2×2 (p3) against Table 9 (p15):
  - first-difference effects: 68.6 − (−52.8) = 121.4 and 67.7 − (−68.6) = 136.3;
  - later-token effects: 0.9 and 15.8;
  - C_OPPOSED = (67.7 + 52.8)/2 ≈ 60.2.
  All match Table 10.
- *Transfer to new proposers and new tasks.* This was fixed before the proposals were generated (HumanEval+/MBPP+, Table 2, p4), and it replaces draft-3's reuse of familiar solvers.
- *Inference-time exchange.* This is new and decisive. Swapping one emitted token at j exchanges grades in 6,905 of 7,002 disagreements, while j+1 exchanges only 357 (p5).

**Correctly retired.**
- *GenSelect as evidence that ties cause position bias.* A ties-only permutation *raised* the gap from 18.00 to 23.25 (draft-2 p6), and a second seed reversed this (draft-3 p7, Table 18).
- *UltraFeedback.* It failed its per-token criterion (draft-1 p17).
- *Draft-1's prospective forecast.* It was beaten by simply carrying forward the development estimate (draft-1 p5).

**Reversals and limits the submission underplays.**
- The "one token" claim is not absolute. On APPS·OLMo, NEXT is 3.39 [1.0, 6.0] (Table 7, p14), and the later-credit coefficient is 4.17 [1.17, 7.29] (Table 11, p16). The paper reports both. They should temper the title.
- The remedies split by family. Worse-order accuracy favours Shared for Qwen and Draw for OLMo in all three tasks (Table 5). The aggregate "no advantage" verdict hides this opposing pattern.
- Draft-1's shuffle remedy was tested on the decisive case, TabMWP with scarce single winners, where it cost 16.17 pp. Draft-3 confirmed this and showed the cost shrinks with a full supply of single winners (19.62 → 1.90; draft-3 p7). The submission's Draw and Shared are evaluated only on BIRD, Spider and APPS (Table 5). The setting where the remedy failed is absent. Draft-1's combined Mix/Tags interventions (draft-1 p16, Table 14) also have no successor.

**Most consequential open question.** Does any real tie convention produce this effect? Solving today's technical problem does not answer it. Localizing the signal at j tells you where to look, not whether real data puts anything there.

## Editorial direction

**The strongest early idea.** It is in draft-1.pdf p3 (audit) and p17 (Tables 15–17). In ordinary language: public selection data already break ties by position. GenSelect teachers pick the earliest passing solution 57% of the time against a 38% uniform baseline, and UltraFeedback keeps the earlier response on almost every equal-score pair. Models trained on such data may therefore inherit a position rule that nobody chose.

**What the original test did and did not answer.** The original comparison permuted displays and remapped targets. That also changed the single-winner examples (draft-1 p3 says so). It therefore tested the whole pipeline, not ties.

The most telling later evidence is draft-2's factorial (p6, Table 21) and draft-3's second seed (p17, Table 18). Holding singles fixed and permuting ties alone did not reliably reduce the gap.

So this is a missing test turned into a failed answer for the causal claim. The *observation* that conventions exist was lost in editing, though it was never refuted; quality may vary with rank, as draft-1 itself notes. A current reader meets the idea only as "prevalence… remains unknown" (p7).

**Rebuilding the story around it.** Would centring the story on this idea explain something the current framing leaves puzzling? Partly. The submission's mechanism predicts why the GenSelect tests were noisy. GenSelect selectors emit an *index* (draft-1 p17), so the branch point is the index token itself. Real lists also contain many competing cues that a uniform permutation leaves intact. A branch-point audit would locate the first divergent token among accepted completions in a real dataset. It would then measure whether the collector's choice there correlates with any input feature (draft-3's Eq. 2 covariance, draft-3.pdf p2). That converts a failed causal test into a measurable quantity.

Under this story, the tag-linkage sweep moves from a side result to the main argument. It sits in Appendix E/F (pp17–24, Tables 25 and 28; Fig. 4). The ideal-learner crossover at ρ = 3/4 (Eq. 4) is matched by an observed sign change between 5/8 and 7/8 in every panel. It is the one quantitative prediction in the archive that works. It is the bridge to "which feature will a given convention teach."

**What to restore or replace.** I would restore one paragraph of the draft-1 audit as motivation, framed honestly as an association. I would move Table 28 and Fig. 4 into the main text. I would replace the Section 7 utility comparison, which favours neither rule, with a shorter statement that a solver priority dominates.

**An idea none of the drafts quite stated.** Three results line up:
- draft-1's finding that the effect is mostly verbatim copying (draft-1 p5, Table 9);
- draft-1's null when copying cannot answer the question (−1.09 and +1.04 pp on transformation items, p7–8);
- the submission's finding that symmetric writers are redirected as readily as trained ones (2,202 vs 2,196, p5).

Together they suggest the writer is "commit at j, then copy." Training credit steers only the commit. The early null is then the predicted boundary of the submission's mechanism, not an unrelated failure.

## Oral-level paper

Suppose you build a review model from verifier-filtered data, and both candidate programs pass. Your intuition says that giving each correct program equal total weight, or randomizing display order, removes any arbitrary preference. It does not. Training credit for an answer is concentrated at the single token where the accepted answers diverge, because everything afterward conditions on a prefix that already names the program. The model learns where to commit and then copies.

The demonstration is direct. Change credit at that token alone and leave the other 30–110 tokens favouring the opposite slot. Writers that both solve a problem unaided then copy the failing proposal in opposite, predictable orders: 1,034 times, never in reverse. Moving the change one token later leaves 2 such events. Exchanging one emitted token at inference swaps outcomes 98.6% of the time. With token marginals held identical, the association between a header and a program still flips all four grades in a third of cases. A simple learner fitted to each next-token distribution separately predicts where the effect changes sign.

What a practitioner can now do is audit the branching prefixes in training targets rather than counts of credited answers. Expect the risk wherever the model's output is mostly a continuation of a supplied candidate.

**The colleague's strongest reason to pass.** Granting every number, the convention was constructed to be maximal, and the deployed writer loses to a priority fallback. The best rival question I found, whether real conventions already do this, would matter more if both held. I would actually pursue the submission's question today, because it is the one with evidence, and it supplies the instrument for the rival. The gap between them closed only in method, not in finding.

I would champion this after a rewrite that puts the tag-linkage prediction up front and states the fallback result plainly. An oral or award vote needs the real-data link.

## Experimental program

**What writing can fix.** Writing can fix the framing and the fallback statement. It can also promote the 3/4 crossover result, and soften "one token" in light of the APPS·OLMo NEXT and later-credit results.

**What reanalysis of existing evidence can show.**
- Relate per-panel C_FIRST to exact-copy rates and output length, using Tables 10 and 15.
- Check whether the effect weakens where writers rewrite rather than copy, using draft-1's transformation items as the template.
- Split Table 5 by family explicitly.

**What needs new observations, in order of importance.**
1. *A branch-point audit of a real selection dataset.* GenSelect or rejection-sampled solutions are candidates. The rival explanation is that teacher choices reflect quality. The revealing comparison is the collector-choice covariance with slot or length at the first divergent token, versus a uniform redraw that holds singles fixed. A null result would bound real-world relevance; a positive result would make the paper.
2. *The feature-general prediction.* Repeat the linkage sweep with length or source label in place of tags. The rival explanation is that slot is special because of attention or positional geometry. If the crossover tracks Eq. 4 for a non-positional feature, the mechanism generalizes.
3. *The Draw and Shared remedies under the TabMWP-style scarce-single-winner regime.* The rival explanation is that remedies only look harmless where single winners are plentiful. This improves on draft-1 and draft-3, where shuffling cost 16–20 pp.

**What to defer.** Defer larger-writer replications and more benchmarks.

## Writing changes and uncertainty

The submission's prose is the tightest of the four. Its opening scenario (p1) and Fig. 1 explain the mechanism faster than any earlier draft. Draft-3 handled contrary evidence better. It foregrounded that returning the preferred proposal beats using the writer (draft-3 p5, Table 2, "Direct"), and that retrying unaided can cost 18.9 pp (draft-3 p5–6). I recommend keeping the submission's structure and adopting draft-3's candour about baselines.

**Suggested argument path.**
- *Section 2, Eq. 2:* only the branch token carries a cross-display contrast.
- *Section 3, Figure 2 and the 2×2 table:* does the branch token beat its own continuation?
- *Table 1:* does it decide real errors?
- *Section 5 exchange:* is the behaviour local at test time?
- *Heading and tag-linkage experiments (with Table 28 and Fig. 4 moved in):* is it about associations rather than counts, and can it be predicted?
- *Transfer (Section 4):* does it survive new proposers?
- *Close:* the fallback dominates, and prevalence is open.

**What to cut back.** Section 7 is a tempting inclusion that distracts. It tests a training rule that the paper concludes offers little basis for preference. Compress it to a paragraph.

**The inference I trust least.** The claim that this effect matters outside constructed conventions. Every draft that tried to show it in public data produced either a confounded comparison or a sign that changed across seeds.
