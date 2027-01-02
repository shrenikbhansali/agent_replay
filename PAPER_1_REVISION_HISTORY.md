# Paper 1 revision history

[Paper 1 master results, methods and evidence](PAPER_1_MASTER_RESULTS.md)

**Submission choice as of 2 January 2027 UTC — Draft D, [One Token of Training Credit Can Decide When a Model Copies the Wrong Program](paper/extensions/training.pdf).** [Anonymous PDF](reviews/v4/extensions/training/anonymous.pdf) · [Frozen tag, checksums and replacement criteria](paper/safe-submission/README.md) · [Latest alternative, E+](paper/eplus/review.pdf)

D is frozen and unsubmitted. Its clearest result is that changing the credit assigned to a single token of a correct program can predict **which failing program a learner will copy on a new problem**. The later drafts ask a more general question about verification. They establish additional ways that correct training data can shape errors, but the evidence for a reliable way to predict or improve an ordinary collection procedure remains incomplete.

[Review scores](#which-pdf-did-the-reviewers-score) · [Early papers](#from-forgetting-to-verified-demonstrations) · [Selection and upgrades](#from-selection-to-a-specific-mistake) · [B through D](#from-b-to-d) · [D to E](#from-d-to-e) · [E+ and later experiments](#from-e-to-e-plus) · [What to recover](#what-to-recover-in-the-next-revision) · [Every PDF](#file-by-file-register)

## Which PDF did the reviewers score?

The numbers link to the first independent simulated ACL reviews, overall out of five. Each row identifies the reviewed version. A dash marks a version with no corresponding pair of independent scores in this record. The [review procedure](reviews/v4/README.md), [earlier score ledger](reviews/v4/VERSIONS.md) and [historical comparison protocol](reviews/v4/correct/ARCHIVE.md) describe what the readers saw.

| Version and reviewed packet | Codex | Claude | What the readings put in question |
|---|---|---|---|
| B · [29 pages, original One Token](paper/one-token/branch.pdf) · [anonymous packet](reviews/v4/submissions.zip), `branch/paper.pdf` | [4](reviews/v4/branch/codex-initial.md) | [3.5](reviews/v4/branch/claude-initial.md) | Could the learner just copy by position? Would the result survive ordinary collection rates? |
| T08 · [56 pages, judge labels](paper/calculation/anonymous.pdf) | [4](reviews/v4/calculation/codex-initial.md) | [3](reviews/v4/calculation/claude-initial.md) | Did the selected judge and long arithmetic protocol establish a transferable result? |
| T11 · [19 pages, verified distillation](paper/relay/anonymous.pdf) | [4](reviews/v4/relay/codex-initial.md) | [3](reviews/v4/relay/claude-initial.md) | Does reducing order sensitivity make the student better, and how informative is this judge? |
| **D · [35 pages, expanded One Token](reviews/v4/extensions/training/anonymous.pdf)** | **[4](reviews/v4/extensions/training/codex-initial.md)** | **[3.5](reviews/v4/extensions/training/claude-initial.md)** | Does the intervention explain consequential errors beyond selecting a position and following it? |
| E · [22 pages, original](reviews/v4/correct/anonymous.pdf) | [4](reviews/v4/correct/blind-codex.md) | [3](reviews/v4/correct/blind-claude.md) | Do the paired-program and filtered-advice experiments support one explanation? |
| E · [22 pages, corrected](paper/correct/review.pdf) | — | — | Corrected the domain counts after the review. |
| E+ · [13 pages](reviews/v4/eplus/blind.pdf) | [3.5](reviews/v4/eplus/codex.md) | [2.5](reviews/v4/eplus/claude.md) | How much is ordinary learning of cue reliability? How much would change across seeds anyway? |
| E+ · [15 pages](reviews/v4/eplus/final/blind.pdf) | [3.5](reviews/v4/eplus/final/codex.md) | [2.5](reviews/v4/eplus/final/claude.md) | More checks, but the tie construction remains artificial and the selection claim needs tighter interpretation. |
| E+ · [16 pages, latest](paper/eplus/review.pdf) | — | — | Added diagnostics after the second round. No blind score carries forward. |

### Why D is still pinned

1. **Comparing versions.** [Claude](reviews/v4/comparison/claude.md) and [Codex](reviews/v4/comparison/codex.md) independently ranked **D > A > B > C** in the [four-way comparison](reviews/v4/comparison/README.md). A and C are the expanded and original *Every Ranking from the Same Answers*, a separate evaluation paper. B and D had identical first-read scores. Both readers preferred D's added calculation and transmission evidence. E did not exist in this comparison.
2. **Oral advocacy.** In [later strategy discussions](reviews/v4/outstanding/README.md), [Claude](reviews/v4/outstanding/claude.md) and [Codex](reviews/v4/outstanding/codex.md) both described D as a clear oral. Neither recommended Outstanding Paper for the completed draft. That judgment was made with additional context.
3. **Looking back after E.** [Codex](reviews/v4/correct/historical-codex.md) would submit E and advocate for an oral. [Claude](reviews/v4/correct/historical-claude.md) would submit D and champion neither for an oral. [Both](reviews/v4/correct/README.md) chose **E for the idea, D for the evidence, V3 for the writing**. The historical 4 for D from Claude and 4.5 for E from Codex answer a different question from the blind scores.
4. **After E+.** The [frozen tag](https://github.com/shrenikbhansali/agent_replay/tree/safe-submission) points to `64feab97`. The choice of D was recorded in `f8156313` and reaffirmed in `5f263f76`. A successor needs first-read overall scores of at least 4 from both readers on the same anonymous PDF, or an explicit Outstanding Paper recommendation for completed work. Neither reviewed E+ met that rule. The latest version is unscored. D remains the submission choice under this rule.

## From forgetting to verified demonstrations

The [early review map](reviews/README.md) ties the original experiments to their contemporary critiques. The later [Codex](reviews/v4/correct/origins-codex.md) and [Claude](reviews/v4/correct/origins-claude.md) surveys supply a retrospective reading of R01–R12. The R and T identifiers below come from that [35-manuscript survey](reviews/v4/correct/ARCHIVE.md), which also included the parallel evaluation project. File numbers refer to the [register](#file-by-file-register). Several early manuscripts entered Git together. Their order describes how the questions relate. An exact reviewer trigger is unknown for many of them.

| Files | What changed | What it left us with |
|---|---|---|
| 01–07 · R01–R03 | The early drafts move from whether corrections stick, through recovery of a private rule with exercises compatible with every rule, to how many new corrections a returning user must supply. | Models with similar current behavior can react differently to identical further supervision. That motivates comparing histories while holding later experience fixed. |
| 08–11 · Successor and R04 | Shifted from recovering a rule to the evidence an agent leaves for its successor and which interactions to retrieve. The [internal review](reviews/early/ACL_REVIEW.md) questioned whether learned search could repay its exploration cost. | [Training and retrieval](notes/439_results.md) and [choice and cost](notes/448_results.md) needed separate comparisons. A simpler policy can defeat a proposed remedy. |
| 12–15 · R05–R06 | Separated assisted performance from unaided practice, then asked what two successful SQL solutions teach differently. | Success does not fix the content or length of the demonstration. Matching targets and token exposure would make the comparison cleaner. See the [prior-work synthesis](directions/PRIOR_WORK_FOR_NEXT_WAVE.md). |
| 16 · R07 | [Replay](paper/replay/replay.pdf) held skill use against changing tool menus. Calibration recovered much of the one-step gap. [Interactive evaluation](notes/889_results.md) showed much smaller effects when an agent could recover. | [Check-in 1](reviews/checkin1/README.md) redirected attention to what remains after assistance is withdrawn. Compare [Agent 1](reviews/checkin1/agent1.md), [Agent 2](reviews/checkin1/agent2.md), the [research plan](reviews/checkin1/Replay_Research_Plan.pdf), [synthesis](CHECKIN1_DIRECTION.md) and [assistance results](notes/921_922_ste_results.md). |
| 17 · R08 | [Identical Answers, Different Mistakes](paper/verified/verified.pdf) fixed the verified calls and varied context. The [two reviews](reviews/verified-successes/README.md) asked whether simple interface conversion would suffice. | The [conversion pilot](notes/1145_pilot.md) changed the ordering of the training histories. Keep the controlled effect and evaluate the straightforward alternative. |
| 18 · R09 | [How Successful Demonstrations Teach Agents to Defer](paper/assistance/assistance.pdf) varied how advice accompanied successful demonstrations. | The [benchmark plan](directions/BENCHMARK_PLAN.md) and work on [assistance](directions/assisted-practice/WAVE4.md), [equally good sources](directions/assisted-practice/WAVE5.md), [choosing a demonstration](directions/assisted-practice/WAVE6.md) and [fixed answers](directions/assisted-practice/WAVE7.md) led to the two-correct-proposal design. |

## From selection to a specific mistake

**19–25 · V1 and V2, R10 and R11.** [What Do Agents Learn When Both Answers Are Correct?](paper/selection/selection.pdf) changed the rule used to select a training target when both proposals passed. Reversing displays enabled matched comparisons. Six V1 builds added real collection examples, cross-task tests, controls for spelling and checks of what readers did on disagreements. [V2](paper/v2/selection.pdf) expanded the arithmetic evidence and retained the TabMWP counterexample. Redrawing a target can reduce a preference and still lower accuracy. See the [V1](paper/selection/README.md) and [V2](paper/v2/README.md) evidence guides.

**26 · V3, R12.** The [two V2 proposals](reviews/v2/README.md) emphasized [what a tie teaches](reviews/v2/SELECTION_RESEARCH_PLAN.md) and [what happens when a solver changes](reviews/v2/SPOTLIGHT_RESEARCH_PLAN_C.md). The [direction before confirmation](PAPER_V3_DIRECTION.md) and [plan after confirmation](PAPER_V3_PLAN.md) explain why [Who Benefits from a Better Solver?](paper/v3/upgrade.pdf) led with deployment. Upgrading the slot favored during training returned **4.80–5.60 percentage points more** in the SQL and Python studies. An execution fallback left little room for a learned selector on LiveCodeBench. The result concerned the difference in gains between slots. It established no general advantage over that fallback. The later [arithmetic record](paper/calculation/record.pdf) found null full-workload upgrade interactions under the original parser. Changing the parser changed solver rankings.

**27–37 · Two branches of V4.** [V3 reviews](reviews/v3/README.md) and the [readiness assessment](reviews/v3/SUBMISSION_READINESS.md) prompted a broader question. Could readers with similar current performance react differently to the same change? The [V4 plan](PAPER_V4_PLAN.md) and [campaign log](CAMPAIGN_V4.md) explain the interleaved commits.

- [T01, Breaking Ties in Training Can Reverse Where a Better Solver Helps Most](paper/v4/README.md) asked what old evaluations can tell us about future replacements. The work added evidence about new answers, matched logs and the cost of learning where to put a solver. Its practical claim depended on which replacement and comparator were available.
- [T02, Training on Two Right Answers Can Teach a Model When to Copy a Wrong One](paper/credit/README.md) made a more discriminating prediction. On a question both writers could solve alone, could changing training history and order identify the precise failure? The public SQL analysis found 665 crossover observations and zero mirrors on 2,568 questions, with 305 distinct questions affected. D later used a different population. The move from averages to a predicted joint error made it possible to ask how little supervision was sufficient.

## From B to D

The retrospective readings by [Claude](reviews/v4/branch/claude-history.md) and [Codex](reviews/v4/branch/codex-history.md) explain what the next draft gained and lost. Claude wanted the collection convention tested in an ordinary pipeline. Codex wanted a link back to improving a component. The later archive surveys by [Claude](reviews/v4/correct/training-claude.md) and [Codex](reviews/v4/correct/training-codex.md) cover the full training and distillation sequence.

**38–46 · One Token, B and T03.** The [original manuscript](paper/one-token/README.md) held the teacher-forced programs fixed and changed credit at the first token where two passing programs differ. [The first reviews and responses](reviews/v4/DECISIONS.md) identified two challenges. A continuation might be easy to copy once the first choice is made, and a strong constructed preference might overstate its importance in ordinary training. Compare [Claude's follow-up](reviews/v4/branch/claude-followup.md), [Codex's follow-up](reviews/v4/branch/codex-followup.md) and [Codex’s proposal to move beyond copying](reviews/v4/branch/codex-beyond.md). [T03](paper/branch/README.md) put the four histories crossing first and later credit up front. It separated the training effect from the ability to redirect a decoder.

**47–60 · T04–T10, the calculation branch.** The [generalization question](reviews/v4/branch/generalization-request.md) was whether the training contrast could predict an error that could not be copied verbatim. See the [task checks](reviews/v4/branch/FACTS_CHECK.md), responses from [Claude](reviews/v4/branch/claude-calculation.md) and [Codex](reviews/v4/branch/codex-calculation.md), and the [experiment guide](paper/calculation/README.md).

| Version | New test | What the next version still needed |
|---|---|---|
| T04 | Use a correct intermediate calculation in training, then test whether a learner computes a specific unshown wrong number. | A learner could select a slot and execute its expression. Could the collector's decision matter without explicitly training that preference? |
| T05–T06 | Vary the letters visible to a judge. Hold the student's input free of those labels, then tighten the balance of assignment across displays. | The label itself cannot be the student's shortcut. The judge can alter which answer accompanies which display. Stronger matched tests did not all pass. |
| T07–T08 | Add a second generation using newly checked traces, without querying the original judge again. Freeze the 56-page paper and a longer evidence record. | The chain established a route for transmission. The judge was selected, the outputs structured and the same seeds reused. Which step carried the association? |
| T09–T10 | Correct the account of paired commands and restore single-success explanations in the reading and long copies. | [Three of six paired-command comparisons passed, all on Qwen](paper/calculation/CORRECTIONS.md). The two-family test still failed. The measured outcomes and the reviewed T08 PDF stayed fixed. |

**61–62 · T11, [How Position Bias Survives Two Rounds of Verified Distillation](paper/relay/README.md).** A shorter rewrite added experiments separating cases with one passing proposal from ties. The selected Mistral judge could transmit a preference even through successes with only one right answer. Reassigning displays at the second transition reduced the mean **within-fit absolute** positional accuracy contrast from **28.5 to 4.4 points**. The earlier **1.3** takes the absolute value after averaging signed effects across fits within a panel. The difference matters because opposite signs can cancel. Accuracy in the worse fixed placement rose from 31.9% to 42.9%, while the better placement fell from 60.4% to 48.7%. The stronger claim about the relative contribution of ties and single successes did not pass throughout. [Both reviews and the subsequent checks](reviews/v4/relay/AFTER_REVIEW.md) explain why this became a bounded consequence in a larger argument.

**63–64 · D, the expansion.** [D](paper/extensions/training.pdf) returned to B's controlled intervention. It used the arithmetic work to rule out literal copying as a necessary condition, added verified transfer to a student and exposed the limits of the public-list evidence. Only the teacher received the single-token intervention in the transmission experiment. The student saw entire verified replies. In the [first reads](reviews/v4/extensions/README.md), Codex rated oral potential high and Claude rated it modest. Both valued the causal demonstration and disagreed about its reach. In the [four-way read](reviews/v4/comparison/README.md), both preferred this combination to B.

- **The event that anchors D.** On 957 SQL and Python conflicts × two learner families × three seeds, FIRST produced **1,034 paired-failure observations out of 5,742**. Both writers had to pass unaided. With proposals, the writer trained to favor the first slot had to pass only when the correct program came first, and its counterpart only when it came last. There were no mirror events. At least one pair showed the event on 456 distinct questions. In 998 events the failures copied the wrong proposal. NEXT had 2 events and LATER 8. The intervention suffices under these protocols. Claims of an intrinsic advantage per unit of update require stronger matching.
- **What both comparative reviewers wanted back from B.** Exchanging the first differing token at inference swapped grades on 6,905 of 7,002 pairs with unequal grades, versus 357 one token later. On the 2,221 common comparisons, preferential and symmetric training yielded 2,202 and 2,196 exchanges. [The inference experiment](paper/correct/credit.tex) shows where decoding can be redirected. The training contrast answers how often the preference develops. The [post-review checks](reviews/v4/correct/CHECKS.md) further separate a full grade exchange from changing one grade.

## From D to E

A practical limitation was already visible in [the evidence considered after B](reviews/v4/branch/generalization-request.md). On public OpenMathReasoning GenSelect lists, changing the first disputed training label shifted the order gap by just +0.57 points for Qwen and +0.52 for OLMo, with a negative third seed for each. A broader reversal of the entire display tests a different intervention. A public collection that shows a skew in which response is retained also needs to expose that cue to the student before a student-side position claim is plausible.

The following consultations shaped the experiments between D and E. None supplied a new manuscript score.

| Question and contemporary reviews | What changed or stopped |
|---|---|
| [Outstanding Paper strategy](PAPER_V4_OUTSTANDING.md) · [First consultation](reviews/v4/outstanding/README.md) · [Follow-up](reviews/v4/outstanding/sufficiency/README.md) | Ask whether logged choices at ordinary frequencies predict specific mistakes and whether targeted repair preserves useful information. D already provides the strong controlled example. |
| [Collection study](PAPER_V4_COLLECTION.md) · [Reviewer response](reviews/v4/collection/README.md) · [Claude's reassessment](reviews/v4/collection/ceiling/README.md) | A gain from shuffling could be routine shortcut removal. Test whether historical success predicts consequential mistakes beyond existing preference for a solver or slot. |
| [Shortcut proposal](PAPER_V4_SHORTCUT.md) · [Critiques](reviews/v4/shortcut/README.md) · [Campaign](PAPER_V4_CAMPAIGN.md) · [Oral](reviews/v4/campaign/README.md) and [spotlight](reviews/v4/campaign/spotlight/README.md) discussions | Require a credible natural workflow and transfer. The two readers disagreed on how much a successful proposed campaign would establish without a public procedure. These judgments were conditional. |
| [Collection-history reviews](reviews/v4/hidden/README.md) · [Held-out development test](results/v4/pairing-probe/README.md) | Text features failed to improve enough over simple structural cues. In 244 of 753 public-list ties several passing continuations were still possible after the first choice. This motivated testing later choices. |
| [Later-token design](notes/V4_CREDIT_NEXT.md) · [Critique](reviews/v4/branches/README.md) · [Award criteria](reviews/v4/branches/outstanding/README.md) | Separate the existence of alternatives from token depth. Both readers wanted causal evidence plus a consequential improvement against strong ordinary alternatives. They differed on whether a forecast alone could suffice. |
| [Teacher transfer](reviews/v4/inheritance/README.md) · [Conditional assignment synthesis](reviews/v4/conditional/README.md) · [Multiway pilot](results/v4/split-credit/README.md) | The no-advice result differed by learner and failed the planned recovery test. Make the matched heading example central, challenge it with quantitative predictions, and ask whether filtering can create an association even when no tie occurs. |

**65–68 · E, [What Do Models Learn When Every Demonstration Is Correct?](paper/correct/correct.pdf).** E made two routes to dependence explicit. Both reviewers of the [original anonymous paper](reviews/v4/correct/anonymous.pdf) caught the same mislabeled subset. The [checks](reviews/v4/correct/CHECKS.md) reconciled the two counts. The [corrected copy](paper/correct/review.pdf) is the source for subsequent use.

1. **Pairing among passing programs.** Both histories give the same counts to programs and headings. Which program follows a given heading changes. On new conflicts the forced headings produced **2,106 joint flips out of 5,742 observations, zero mirrors**. The corrected breakdown is 1,998/4,590 SQL and 108/1,152 Python. The original prose used the stricter exact-copy subset's domain counts, 1,764 and 90, which sum to **1,854**. [Compare the corrected definition](paper/correct/opening.tex) with the [record of the correction](reviews/v4/correct/README.md). D's paired failures and E's heading flips are different events on the same size panel. Never sum them.
2. **Predicting a reversal.** Conditional credit predicted the sign change of all six panel means. Only five panels passed the stronger all-seed criterion. Matching conditional odds did not yield equivalent magnitudes. A simpler rule can also predict the signs. This is stronger evidence for direction than for the size or uniqueness of the proposed explanation.
3. **Selection with one passing calculation.** Advice started fair. If the teacher passes with probabilities `a` and `b` under helpful and misleading advice, respectively, the helpful share among successes is `a/(a+b)`. It was 70.07% for OLMo and 41.55% for Mistral. Only OLMo met the positive-teacher eligibility criterion. The [five-seed study](reviews/v4/conditional/ADVICE.md) kept the same verified targets and compared retaining advice, redrawing it and removing it. Keep minus Redraw increased sensitivity to the specified wrong answer by **13.25 points for Qwen and 14.06 for OLMo** on 924 development conflicts. Keep minus Remove intervals included zero. Redraw might teach students to discount a cue they would otherwise use. The experiment isolates a change on retained examples, leaving the total effect of filtering unresolved.
4. **The cost of weakening reliance.** [Redraw versus Keep](paper/correct/advice.tex) improved accuracy with misleading advice by 10.73/9.62 points for Qwen/OLMo and cost 11.11/10.31 points with helpful advice. A 50/50 mixture gave −0.19/−0.35 points, insufficient evidence for equivalence. A stronger fixed proposer still won on the broader 768-question evaluation.

The [historical review](reviews/v4/correct/README.md) explains the split. Codex valued a new experimentally tested prediction. Claude wanted evidence that the same account explained what the student learned in the advice study. The headings establish what balanced counts can miss. The advice study changes the reliability of an observable cue. A common theme does not by itself supply a common mechanism.

### What happened to the proposed stronger claim?

The [next proposal](reviews/v4/next/README.md), informed by [Claude](reviews/v4/next/claude.md) and [Codex](reviews/v4/next/codex.md), asked whether teacher failures could predict student behavior. One test asked whether the student would reverse its dependence when the advice was usually wrong. [All 440 student fits](results/v4/signed_advice/RESULTS.md) finished. Students became less sensitive with very unreliable advice, but did not systematically do the opposite. Only **26 of 10,529** questions qualified for the planned transfer test. A later first-line termination rule yielded 526 conflicts including the original 26. It changed the protocol after the shortfall was visible. The larger analysis is exploratory. The [strategy decision](reviews/v4/ceiling/README.md) and its [Claude](reviews/v4/ceiling/claude.md) and [Codex](reviews/v4/ceiling/codex.md) consultations leave the transfer claim unconfirmed.

## From E to E Plus

**E+, [Correct Answers, Different Lessons: What Verification Leaves Uncontrolled](paper/eplus/correct.pdf),** was an editorial and evidence-reconstruction branch based on corrected E. The supplied cross-review synthesis favored E's question, a compact D intervention and a short T11 consequence. The [handoff](EPLUS_HANDOFF.md) records that the separate review folders from the Mac archive were unavailable on ICE. This account relies on the supplied synthesis and the linked repository reviews. E+ used existing data and new analyses of saved outcomes. The retrieval experiments below were kept separate.

| Anonymous copy | Revision and trigger | What remained unresolved |
|---|---|---|
| [13 pages](reviews/v4/eplus/blind.pdf) · [Codex](reviews/v4/eplus/codex.md) · [Claude](reviews/v4/eplus/claude.md) | Put matched program pairings and advice retention first. Compressed D and T11. Made the corrected event counts, failed predictions and helpful-versus-misleading trade-off visible. | The readers wanted a control preserving cue reliability while breaking finer associations, evidence for the other teacher, and a scale for ordinary fit variation. |
| [15 pages](reviews/v4/eplus/final/blind.pdf) · [Codex](reviews/v4/eplus/final/codex.md) · [Claude](reviews/v4/eplus/final/claude.md) | Brought in the existing stratified permutations, negative-teacher comparisons, failed transfer and seed disagreement. Made it harder to mistake the Keep–Redraw difference for the entire contribution of filtering. | The common interpretation was still disputed. A student could simply adapt to cue reliability. The second round also raised questions about absolute accuracy and failure attribution. |
| [16 pages](paper/eplus/review.pdf) · [Reading copy](paper/eplus/correct.pdf) | Added within-history comparisons of the joint flip, absolute accuracies, the part of the effect outside exact copies, comparative intervals, revised framing and three related works. [Evidence and objections](paper/eplus/CLAIMS.md) · [Manifest](paper/eplus/evidence_manifest.csv) · [References](paper/eplus/REFERENCE_AUDIT.md) · [Reproduction limits](paper/eplus/README.md) | The within-history comparisons reuse seeds. The extra analyses strengthen attribution on existing examples. The draft has not had a fresh blind read. |

### What the lower scores can tell us

This is an interpretation of the critiques. A single first read per reviewer and version cannot isolate what caused a change in score.

- **D asked for a specific prediction.** The reader could see the two passing solutions, the one training change and the particular paired failure that would count. The arithmetic result answered an obvious objection to that same claim.
- **E raised the stakes and the burden of explanation.** Matching marginals while changing a pairing is a strong counterexample. Retaining successful choices also changes how reliable the cue is. An explanation of one effect need not explain the other. The readers disagreed on how much this gap mattered.
- **E+ made more evidence auditable but did not resolve that disagreement.** More controls established which outcomes changed. They also exposed how little was identified about the origin of reliance. Shuffling could teach indifference and sacrifice useful information. The constructed pairing and the selected-teacher study still left the practical question open.

### The forecast branch after E

The [decision brief](research/forecast/research_plan.md) asked whether an audit could predict reliance on a new learner and guide a useful decision. The [public-list and retrieval pilots](research/forecast/README.md) led to a [locked OLMo test](research/forecast/protocols/B1.md) with [forecasts](research/forecast/protocols/B1.json) at `ff404464`, followed by [results](research/forecast/reports/B1_tables.md) and a [stop decision](research/forecast/reports/decision.md) at `470d743f`. The [run registry](research/forecast/reports/runs.csv) includes failed attempts.

- **What traveled.** In a BM25 adaptation of SQuAD 1.1, the student saw a single passage without its rank. Holding the retained questions and answers fixed, Keep minus Redraw was +4.54 points with the top passage and −5.08 with the second. The change in the gap was **9.62 points** with a paired 95% interval of **[7.52, 11.71]** across five paired seeds and 1,536 sampled questions from 48 held-out articles. The second rank is a stress test. Passage content and usefulness change with it.
- **What failed.** The audit's mean absolute error was 2.50 points against 2.40 for the simpler unscaled forecast. Its training policy did not establish native utility preservation or superiority to the reliability threshold. The full-solution reserve stayed closed. This is a useful extension beyond visible candidate position. The predictive and decision claims failed their planned tests. The [manuscript outline](research/forecast/outline.md) remains an outline.
- **Which decision governs.** The forecast memo's “protected base” refers to E+ within that experiment. The subsequent [submission decision](paper/safe-submission/README.md) explicitly keeps D. E+, its supplement and the forecast results have never been silently merged into D.

## What to recover in the next revision

| Recover | Preserve the qualification |
|---|---|
| V3's opening with a consequential choice and a simple alternative | Show absolute performance on a complete workload. A large conditional effect can coexist with a stronger fixed proposer. |
| B's inference demonstration with D's symmetric control | Redirection during decoding is possible even without preferential training. |
| D's matched intervention and predicted error | Preserve the full denominator, unique-question count and failure of the matched-update comparisons. |
| T11's second verified transition | State which judge was selected, which candidates were visible and when absolute values were taken. |
| E's matched-count illustration and no-ties experiment | Name each intervention and its population. Keep the failed sign, magnitude and transfer predictions visible where relevant. |
| E+'s claim-level evidence and the retrieval study's useful-context trade-off | An audit should beat a simple forecast and change a decision on fresh evidence before it becomes the headline. |

For a new revision, append its frozen PDF, UTC date, source commit, parent, reason for the change, evidence added or reused, adverse outcomes, exact review links and decision here. Update the [submission record](paper/safe-submission/README.md) separately if the choice changes. Keep the original PDFs and first reviews intact.

## File-by-file register

The [Paper 1 archive](paper/archives/paper-1-iterations.zip) at `54b2e19b` contains **68 PDFs, 2,112 pages**. Extract it and open `paper-1-iterations/index.html` for local navigation. The numbers below are one-based rows of `paper-1-iterations/manifest.csv` in its original order. That file supplies the full titles, dates, paths, SHA-256 digests and source commits. The ten working copies have no recorded source commit. Dates below use month-day and UTC time. December is 2026 and January is 2027. File or commit times can differ from drafting dates. All 68 file hashes matched the manifest and the 58 with Git origins matched their stored bytes when this register was assembled. These checks establish document identity only.

Each linked commit abbreviation opens the archived source PDF, except file 43, which opens its containing ZIP. Working-copy names are relative to `06-Working-copies/` in the archive. The notes distinguish content revisions, supplements and renderings. The register covers this archive and the subsequent E+ manuscripts through `5f263f76`. The scope excludes intermediate TeX edits without a distinct archived PDF, presentation figures and the separate ranking-paper archive.

<details>
<summary>Recovery, practice and replay · 01–18</summary>

| File | UTC | PDF at commit or working file | Pages | Version and change |
|---|---|---|---:|---|
| 01 | 12-16 07:15 | `01-Continual-before182.pdf` | 21 | *Can an Agent Recover a Rule It Has Stopped Following?* · Four possible rules can yield the same observed defaults. |
| 02 | 12-16 08:13 | `02-Continual-before186.pdf` | 23 | *Can Practice Restore a Rule It Cannot Teach?* · Reframes recovery as practice compatible with every private rule. |
| 03 | 12-16 08:36 | `03-Continual-before189.pdf` | 29 | Compares rehearsal and inferring a rule from score vectors. |
| 04 | 12-16 09:29 | `04-Continual-before208.pdf` | 32 | Expanded record of the same practice question. |
| 05 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/earlier_151.pdf) | 24 | *Can a Continually Learning Language Model Still Take a Correction?* · R01 · How timing affects a later correction. |
| 06 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/continual.pdf) | 34 | *Can Practice Restore a Rule It Cannot Teach?* · R02 · Practice, recovery and the fixed-model comparison. |
| 07 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/visitors.pdf) | 15 | *How Many Corrections Does a Forgetful Agent Need?* · R03 · Measure recovery by corrections a returning user must supply. |
| 08 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/revisions/270/skills_review.pdf) | 19 | *What Does an Agent Teach Its Successor?* · Revision 270 · Anonymous successor manuscript. |
| 09 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/revisions/270/skills.pdf) | 19 | Revision 270 · Match current search success, vary what enters memory together. |
| 10 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/skills_review.pdf) | 28 | *What Should a Learning Agent Look Up?* · R04 · Anonymous lookup manuscript. |
| 11 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/skills.pdf) | 28 | R04 · Add an agent revising search as its skills change. |
| 12 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/agents_review.pdf) | 16 | *What Should an Agent Practice After It Succeeds?* · R05 · Anonymous practice manuscript. |
| 13 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/agents.pdf) | 16 | R05 · Episodic recall can hide failures on new requests. |
| 14 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/handoff_review.pdf) | 17 | *What Can an Agent Teach Its Next Version?* · R06 · Anonymous handoff manuscript. |
| 15 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/handoff.pdf) | 17 | R06 · Test how feedback changes what a successor learns from accepted work. |
| 16 | 12-21 21:46 | [`f29d88f7`](https://github.com/shrenikbhansali/agent_replay/blob/f29d88f72e503f3cd942bc857c1bfae355c12c1e/paper/replay/replay.pdf) | 40 | *What Does Replay Teach an Agent to Rely On? Display-Conditioned Skill Priors and Archive Calibration* · R07 · Display-conditioned skill priors and archive calibration. |
| 17 | 12-23 18:37 | [`c81306b4`](https://github.com/shrenikbhansali/agent_replay/blob/c81306b42f4c85188d406d4cda65af54a34e02ea/paper/verified/verified.pdf) | 35 | *Identical Answers, Different Mistakes What Agents Learn from the Contexts of Verified Calls* · R08 · Keep verified calls fixed while changing their contexts. |
| 18 | 12-24 00:07 | [`6706ecfa`](https://github.com/shrenikbhansali/agent_replay/blob/6706ecfabc813be2f2891870e824b2cce4f246b3/paper/assistance/assistance.pdf) | 14 | *How Successful Demonstrations Teach Agents to Defer* · R09 · Relate success during training to later deference. |

</details>

<details>
<summary>Selection and replacement · 19–26</summary>

| File | UTC | PDF at commit or working file | Pages | Version and change |
|---|---|---|---:|---|
| 19 | 12-24 02:50 | [`b5df867d`](https://github.com/shrenikbhansali/agent_replay/blob/b5df867db7fe3b576e96871557198f6cbeabc6f0/paper/selection/selection.pdf) | 15 | *What Do Agents Learn When Both Answers Are Correct?* · V1.1 · Paired histories, both proposals pass during training. |
| 20 | 12-24 03:22 | [`a2127df2`](https://github.com/shrenikbhansali/agent_replay/blob/a2127df2adf110ef84b23cda601ee70eea6a9c7b/paper/selection/selection.pdf) | 15 | V1.2 · Compare 62,113 released targets with source lists and revise SQL. |
| 21 | 12-24 03:53 | [`23d22909`](https://github.com/shrenikbhansali/agent_replay/blob/23d22909a8f0b6076a779ac685b38e8ce0807fcc/paper/selection/selection.pdf) | 16 | V1.3 · Transfer in both directions and reconstruct whole-solution copying. |
| 22 | 12-24 04:38 | [`12eedc25`](https://github.com/shrenikbhansali/agent_replay/blob/12eedc25da4399c0b6c5ac056b870e4619b3b1fb/paper/selection/selection.pdf) | 18 | V1.4 · Second SQL seed, complete-task rescue and spelling controls. |
| 23 | 12-24 05:20 | [`06d28a12`](https://github.com/shrenikbhansali/agent_replay/blob/06d28a127e669419343601d9229562fa054d3b88/paper/selection/selection.pdf) | 23 | V1.5 · More students, verifiers, public data, answer formats and unaided tests. |
| 24 | 12-24 06:22 | [`f97650bc`](https://github.com/shrenikbhansali/agent_replay/blob/f97650bc2561b1bc182c3824dab514fcaf65add4/paper/selection/selection.pdf) | 27 | V1.6 · R10 · Paired reversals, solver forecasts and recovery beyond displayed answers. |
| 25 | 12-24 23:16 | [`cbb68a40`](https://github.com/shrenikbhansali/agent_replay/blob/cbb68a40debb91084580c50085ee7fb38fd38894/paper/v2/selection.pdf) | 32 | V2 · R11 · Expanded arithmetic replication and collection tests, including TabMWP. |
| 26 | 12-27 05:04 | [`8f78d3e6`](https://github.com/shrenikbhansali/agent_replay/blob/8f78d3e623532cbb7fe53826dd3eb88e44a03bfe/paper/v3/upgrade.pdf) | 18 | *Who Benefits from a Better Solver? How Tie-Breaking Shapes Learned Selection* · V3 · R12 · Lead with returns from actual solver replacements. |

</details>

<details>
<summary>Allocation and training credit · 27–37</summary>

| File | UTC | PDF at commit or working file | Pages | Version and change |
|---|---|---|---:|---|
| 27 | 12-27 12:03 | [`5ff4e12c`](https://github.com/shrenikbhansali/agent_replay/blob/5ff4e12cafff351d34d8b3294bc57cc089a27618/paper/v4/allocation.pdf) | 20 | *Breaking Ties in Training Can Reverse Where a Better Solver Helps Most* · Allocation 1 · Two correct targets and two failed incumbent proposals. |
| 28 | 12-27 12:10 | [`ec2948c9`](https://github.com/shrenikbhansali/agent_replay/blob/ec2948c9e704ebe9efc2e439e20b72cf3fb61a1f/paper/v4/allocation.pdf) | 21 | Allocation 2 · Trace newly available answers through unrestricted writers. |
| 29 | 12-27 12:24 | [`e97240e3`](https://github.com/shrenikbhansali/agent_replay/blob/e97240e37f640df1f1a4c0ab0cadb169b2eab879/paper/v4/allocation.pdf) | 23 | Allocation 3 · On-demand paired calls, finite-population risk and incremental costs. |
| 30 | 12-27 13:21 | [`e796e141`](https://github.com/shrenikbhansali/agent_replay/blob/e796e141b88a74e24f4154a6b57cdc3eb6672bef/paper/credit/credit.pdf) | 17 | *Training on Two Right Answers Can Teach a Model When to Copy a Wrong One* · Credit 1 · Joint errors despite solo success and the cost of one common order. |
| 31 | 12-27 13:43 | [`3cf49e6c`](https://github.com/shrenikbhansali/agent_replay/blob/3cf49e6c23f98cfe3f1c08be1cc060e6d62591ea/paper/credit/credit.pdf) | 19 | Credit 2 · Public SQL copying, model names and weak supervision. |
| 32 | 12-27 13:55 | [`76096d38`](https://github.com/shrenikbhansali/agent_replay/blob/76096d38d0ce6b687fda5e713e019d6c322d1372/paper/v4/allocation.pdf) | 24 | Allocation 4 · Score decomposition and failed constant-shift comparison. |
| 33 | 12-27 14:06 | [`4c904115`](https://github.com/shrenikbhansali/agent_replay/blob/4c904115205045c97d4b5ce04cab57bc4d5a717d/paper/credit/credit.pdf) | 19 | Credit 3 · Separate teacher credit from display and add a second paired seed. |
| 34 | 12-27 14:34 | [`6c8ac404`](https://github.com/shrenikbhansali/agent_replay/blob/6c8ac404663ecefd959c75276afcadfb0146e8d5/paper/credit/credit.pdf) | 20 | Credit 4 · Bound what separate writer evaluations can show. |
| 35 | 12-27 14:50 | [`d08424fb`](https://github.com/shrenikbhansali/agent_replay/blob/d08424fbf0bc2ff7c53e00a41cb4fb8ea1904d61/paper/credit/credit.pdf) | 20 | Credit 5 · Exact bounds for one paired count, checked on small groups. |
| 36 | 12-27 18:16 | [`206b7d37`](https://github.com/shrenikbhansali/agent_replay/blob/206b7d37a9d8f793cbb6ebf745d156929c71474d/paper/v4/allocation.pdf) | 27 | Allocation 5 · T01 · Matched old logs and a bit revealing a preference. |
| 37 | 12-28 02:45 | [`330c141e`](https://github.com/shrenikbhansali/agent_replay/blob/330c141ee8e7d4eec861effb967649db07b04e8e/paper/credit/credit.pdf) | 22 | Credit 6 · T02 · Public SQL replication, first-token and runner-up tests. |

</details>

<details>
<summary>One Token through T03 · 38–46</summary>

| File | UTC | PDF at commit or working file | Pages | Version and change |
|---|---|---|---:|---|
| 38 | 12-28 07:09 | [`d55a2bb8`](https://github.com/shrenikbhansali/agent_replay/blob/d55a2bb8246129ce4ae6016a4f24097da78d880c/paper/branch/branch.pdf) | 19 | *One Token of Training Credit Can Decide When a Model Copies the Wrong Program* · Early 1 · Three-seed first-difference experiment. |
| 39 | 12-28 08:28 | [`3920019f`](https://github.com/shrenikbhansali/agent_replay/blob/3920019f94cfb6c186ce3d9684078a91762feccd/paper/branch/branch.pdf) | 26 | Early 2 · Equal credit per program, five association levels and decoding. |
| 40 | 12-28 08:44 | [`de81ae86`](https://github.com/shrenikbhansali/agent_replay/blob/de81ae861ec613f7125552b1c8874e8f81698821/paper/branch/branch.pdf) | 26 | Early 3 · Verify 24 decoding interventions and update three-seed results. |
| 41 | 12-28 08:53 | [`de724ffa`](https://github.com/shrenikbhansali/agent_replay/blob/de724ffa2984aff59fbec871086aced5517f6586/paper/branch/branch.pdf) | 26 | Early 4 · Confirm conditional preferences with equal program credit. |
| 42 | 12-28 09:39 | [`e376c19c`](https://github.com/shrenikbhansali/agent_replay/blob/e376c19ca7a0200b1f6720eb3dfb1e2162dd3a64/paper/branch/branch.pdf) | 29 | B · Reading copy with prospective solver transfer. |
| 43 | 12-28 10:58 | [`4950f0d7`](https://github.com/shrenikbhansali/agent_replay/blob/4950f0d700bc00564f118648e463bbb905c93ac8/reviews/v4/submissions.zip) | 29 | B · Anonymous first read in `branch/paper.pdf` inside the linked ZIP. |
| 44 | 12-28 11:04 | [`9807548f`](https://github.com/shrenikbhansali/agent_replay/blob/9807548fa299392b678db8d3de208cdb361e5e38/paper/branch/branch.pdf) | 31 | After B · Four histories separate training credit, copying and redirection. |
| 45 | 12-28 13:05 | `05-One-Token-Anonymous.pdf` | 31 | Local anonymous layout of the 31-page paper. |
| 46 | 12-28 13:07 | [`93b0670f`](https://github.com/shrenikbhansali/agent_replay/blob/93b0670f5d04189a6a13ab86505db20b7feb5af0/paper/branch/branch.pdf) | 31 | T03 · Revised reading copy with an AI acknowledgment. |

</details>

<details>
<summary>Calculation and distillation · 47–62</summary>

| File | UTC | PDF at commit or working file | Pages | Version and change |
|---|---|---|---:|---|
| 47 | 12-29 04:12 | [`78474a8f`](https://github.com/shrenikbhansali/agent_replay/blob/78474a8fd1048adf4cbd958b41434ff4b76b50f1/paper/calculation/working/working.pdf) | 21 | *When Correct Solutions Teach Different Mistakes* · T04 · Can credit predict an unshown numerical mistake? |
| 48 | 12-29 08:34 | `06-Correct-solutions-long.pdf` | 70 | T04 line · Longer pilot layout. |
| 49 | 12-29 09:14 | [`94c90eda`](https://github.com/shrenikbhansali/agent_replay/blob/94c90edad120fe6a6925c2e1f502203ac9b8bb88/paper/calculation/letters/letters.pdf) | 33 | *How Two Letters in a Judge’s Prompt Change a Student’s Arithmetic* · T05 · Judge-only labels, one display and cross-family teaching. |
| 50 | 12-29 14:57 | [`1b8c88d3`](https://github.com/shrenikbhansali/agent_replay/blob/1b8c88d384cca28b4eab1e4a6989e287dd8d4863/paper/calculation/shuffles/shuffles.pdf) | 28 | *How Two Letters Seen Only by a Judge Shape a Student’s Mistakes* · T06 · Balanced joint assignment and paired evidence. |
| 51 | 12-29 15:01 | `07-Judge-and-student-long.pdf` | 51 | T06 line · Longer pilot review layout. |
| 52 | 12-29 16:47 | [`fecc86f0`](https://github.com/shrenikbhansali/agent_replay/blob/fecc86f0ba2b07667a94638411b1eb492c1c375f/paper/calculation/generations/generations.pdf) | 46 | *A Judge’s Option Labels Shape Arithmetic Errors Two Generations Later* · T07 · Second generation and the fixed-reply shuffle. |
| 53 | 12-29 17:35 | `08-Option-labels-preflight.pdf` | 56 | Preflight of the 56-page option-label manuscript. |
| 54 | 12-29 17:36 | `09-Option-labels-record-preflight.pdf` | 105 | Preflight of the 105-page evidence record. |
| 55 | 12-29 17:54 | [`084a4781`](https://github.com/shrenikbhansali/agent_replay/blob/084a4781133ae1e99fa6481170ecf47868c9f741/paper/calculation/anonymous.pdf) | 56 | T08 · Frozen anonymous first read. |
| 56 | 12-29 17:54 | [`084a4781`](https://github.com/shrenikbhansali/agent_replay/blob/084a4781133ae1e99fa6481170ecf47868c9f741/paper/calculation/calculation.pdf) | 56 | First reading copy of the 56-page paper. |
| 57 | 12-29 17:54 | [`084a4781`](https://github.com/shrenikbhansali/agent_replay/blob/084a4781133ae1e99fa6481170ecf47868c9f741/paper/calculation/record.pdf) | 105 | First extended evidence record. |
| 58 | 12-29 18:04 | `10-Option-labels-Anonymous.pdf` | 56 | Local alternate anonymous rendering. |
| 59 | 12-29 18:05 | [`915e9d44`](https://github.com/shrenikbhansali/agent_replay/blob/915e9d44bfe383de9c3a05d609e062e11a950ec9/paper/calculation/calculation.pdf) | 56 | T09 · Corrected paired-command prose and appendix explanations. |
| 60 | 12-29 18:05 | [`915e9d44`](https://github.com/shrenikbhansali/agent_replay/blob/915e9d44bfe383de9c3a05d609e062e11a950ec9/paper/calculation/record.pdf) | 106 | T10 · Revised extended record accompanying T09. |
| 61 | 12-29 18:24 | [`7146129f`](https://github.com/shrenikbhansali/agent_replay/blob/7146129ffc3d250873ba6b95a15742eb6466d378/paper/relay/anonymous.pdf) | 19 | *How Position Bias Survives Two Rounds of Verified Distillation* · T11 · Anonymous first read of the compressed distillation argument. |
| 62 | 12-29 18:24 | [`7146129f`](https://github.com/shrenikbhansali/agent_replay/blob/7146129ffc3d250873ba6b95a15742eb6466d378/paper/relay/relay.pdf) | 19 | T11 · Reading copy with tie and single-success analysis. |

</details>

<details>
<summary>D and E · 63–68</summary>

| File | UTC | PDF at commit or working file | Pages | Version and change |
|---|---|---|---:|---|
| 63 | 12-29 22:29 | [`ba4d7bd6`](https://github.com/shrenikbhansali/agent_replay/blob/ba4d7bd663d2bd733b7e2c964b5dbec3ddc2d972/paper/extensions/training.pdf) | 35 | *One Token of Training Credit Can Decide When a Model Copies the Wrong Program* · D · Pinned reading copy combining programs, computation and transmission. |
| 64 | 12-30 02:36 | [`72a582a0`](https://github.com/shrenikbhansali/agent_replay/blob/72a582a0614ccd1e4f949581214fe68d98b418a2/reviews/v4/extensions/training/anonymous.pdf) | 35 | D · Frozen anonymous first read. |
| 65 | 12-31 23:58 | [`32d4954e`](https://github.com/shrenikbhansali/agent_replay/blob/32d4954ea09aa31d1e777e34f1231658c0317c84/paper/correct/correct.pdf) | 22 | *What Do Models Learn When Every Demonstration Is Correct?* · E · Original reading copy. |
| 66 | 12-31 23:58 | [`32d4954e`](https://github.com/shrenikbhansali/agent_replay/blob/32d4954ea09aa31d1e777e34f1231658c0317c84/paper/correct/review.pdf) | 22 | E · Anonymous first read before the correction. |
| 67 | 01-01 00:11 | [`f279c6c3`](https://github.com/shrenikbhansali/agent_replay/blob/f279c6c3180f26d294bc1e5da24eb5c36729844a/paper/correct/correct.pdf) | 22 | E · Corrected reading copy distinguishing the joint and exact-copy counts. |
| 68 | 01-01 00:11 | [`f279c6c3`](https://github.com/shrenikbhansali/agent_replay/blob/f279c6c3180f26d294bc1e5da24eb5c36729844a/paper/correct/review.pdf) | 22 | E · Corrected anonymous copy, no separate first read. |

</details>

### Subsequent E+ files

These five PDFs postdate the ZIP. Times below are UTC on 1 January 2027 and identify when each version entered this local branch. The 15-page anonymous PDF was also archived at `e3cef1e6` with identical bytes. The folder called `final` holds that second review, while the latest manuscript has 16 pages.

| File | UTC | First stored in | Pages | Copy and SHA-256 prefix |
|---|---|---|---:|---|
| 69 | 22:21 | `d275d622` | 13 | [First blind review](reviews/v4/eplus/blind.pdf) · `9c21d18521d3` |
| 70 | 22:21 | `d275d622` | 15 | [Second blind review](reviews/v4/eplus/final/blind.pdf) · `015828911cc5` |
| 71 | 22:21 | `d275d622` | 15 | Earlier reading copy, recover with `git show d275d622:paper/eplus/correct.pdf` redirected to a new PDF · `0d8b2dffd0d4` |
| 72 | 22:39 | `e3cef1e6` | 16 | [Latest anonymous copy](paper/eplus/review.pdf) · `0bf5a5faf61a` |
| 73 | 22:39 | `e3cef1e6` | 16 | [Latest reading copy](paper/eplus/correct.pdf) · `a523a94c6fe2` |
