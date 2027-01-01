# Recommendation: make verification itself the subject of Paper 1

I would pursue **a narrower, more ambitious successor to E**, tentatively titled *What Survives Verification? How Correct Demonstrations Teach Models Which Advice to Trust*. Keep D, strengthened by E’s conditional-boundary experiment, as the alternative manuscript.

D offers the more secure contribution today. But its central finding—that supervision at a branching prefix can determine which program gets copied—has a lower ceiling than a demonstrated ability to predict downstream mistakes from the collection process itself.

The single most important unresolved causal question is:

> **Does correctness filtering transmit the direction of an association between context and correctness to students, or does randomizing that context primarily suppress susceptibility that students already exhibit without such supervision?**

The advice experiment is not a distraction. It is the experiment that determines whether the broader paper deserves to exist. Another positive Keep–Redraw comparison would not resolve this question.

## 1. What the existing evidence supports

The teacher experiment establishes a striking property of the training data. Initially fair advice becomes 70.07% correct among OLMo’s retained GSM8K examples and 41.55% correct among Mistral’s. The signs recur on BIRD. This is a property of particular teacher–prompt combinations, not a stable disposition of either model.

The student evidence establishes something narrower. Keep increases sensitivity to the specified wrong result over Redraw by 13.25 and 14.06 percentage points. But Keep minus Remove is −3.31 and +3.28 points, with both intervals including zero. Neither equality nor induced susceptibility is established. Oppose’s failure to produce negative sensitivity is additional adverse evidence against simple directional transmission.

I would restore three pieces of the archive:

- **D’s factorial comparison and independent-proposer transfer.** On APPS with OLMo, changing the first disputed token’s credit at fixed continuation credit moves the raw order gap from +68.6 to −52.8 points. The HumanEval+/MBPP+ result gives 183 paired errors in 666 repeated comparisons on 111 conflicts, versus zero one token later. Together these establish controlled sufficiency, not privileged influence per unit of gradient.
- **T11’s single-success intervention.** Redrawing displays on single successes accounts for an estimated 7.4 points of the signed reduction in the factorial decomposition, alongside 21.7 from ties. This is direct evidence that acceptance-dependent context matters downstream. The stronger comparison between contributions failed its joint criterion. The matched two-generation experiment separately establishes sufficiency under selection, not prevalence.
- **D’s public-list comparison.** Restore the 256-problem full-versus-reduced-list test: the intervention effect differs by 26.17 and 30.47 points, while mean accuracy on full lists falls. Report the original mixed result on 640 lists. Remove the selected 139-list pilot from the main narrative.

Keep E’s heading counterexample and moving boundary, but acknowledge that \(q+\rho-1\) predicts the same sign as the conditional odds. The boundary does not identify normalized-odds learning. One seed violated the planned criterion; matched odds did not establish matched magnitudes.

**The exchange checks warrant a better behavioral result, not a stronger training mechanism.** Among 7,002 initially unequal pairs, exchanging at \(j\) redirects 6,905 and destroys the sole success in 47. At \(j+1\), it redirects 357 but destroys the sole success in 4,524. Across all 11,484 pairs, the later intervention changes exactly one grade 40.1% of the time. Show these transitions together. The symmetric control redirects copies almost equally well. These are retrospective analyses of existing generations, not replication or evidence of a neural commitment mechanism.

Correct the heading breakdown: 1,998 SQL and 108 Python four-flips; 1,764 and 90 are the twelve-copy subset.

## 2. Decisive experiment: can the collection audit predict the sign?

Run a newly registered **two-teacher, four-policy experiment**, with Mistral’s negative association as the main prospective prediction. Preserve the original positive-only eligibility decision permanently. This is a different experiment, motivated by an observed teacher result, registered before new student outcomes.

For each teacher and paired seed, independently sample one order, lettering and endorsement per eligible training question, then retain exactly the teacher’s successful choices. Reconstruct and independently check the numerical targets. On that identical retained population train:

| Policy | Training endorsement |
|---|---|
| Keep | Original successful teacher encounter |
| Fair | Independently reassigned, correct on 50% |
| Rate-matched | Reassigned independently of the teacher’s item-specific choices, preserving Keep’s realized correct count |
| Remove | Absent |

For reassignment, randomize which questions receive correct endorsements, not merely which letters are shuffled. Fix the retained IDs, displays, targets, initialization, batch order, response-token denominators and optimization schedule. Document realized letter, slot and proposer imbalances. The reassigned examples need not have been encounters the teacher would have passed: the intervention occurs **after** verification.

Let \(S\) retain E’s definition: the difference in exact wrong-result rates under misleading versus helpful advice. Predict, separately for each student,

\[
D_{\mathrm{OLMo}}=S_{\rm Keep}-S_{\rm Fair}>0,\qquad
D_{\mathrm{Mistral}}=S_{\rm Keep}-S_{\rm Fair}<0.
\]

The Mistral prediction is materially harder. Its retained reliability is only 8.45 points below chance, not the mirror of OLMo’s enrichment.

The rate-matched arm separates two explanations:

\[
D=(S_{\rm Keep}-S_{\rm matched})
 +(S_{\rm matched}-S_{\rm Fair}).
\]

The second term tests aggregate reliability on the selected population. The first asks whether *which examples* received informative suggestions matters beyond that rate. A demonstrably small first term would make a remarkably cheap collection audit plausible. A substantial residual would make the research more interesting: global reliability would be an inadequate statistic.

Do not compare the two teachers’ raw student scores as if teacher identity were randomized on common training examples. Their acceptance masks select different populations. The causal contrasts are within teacher. And even opposite \(D\) signs establish opposite **changes** in reliance, not necessarily outright contrarian behavior. That requires negative absolute \(S\), supported by the component error and accuracy rates.

### Interpreting the outcomes

| Observed pattern | Defensible interpretation |
|---|---|
| Remove is sensitive; Fair reduces sensitivity; both Keep policies resemble Remove | Existing task-adapted susceptibility and suppression dominate. |
| Positive Keep exceeds Fair; negative Keep falls below Fair | Students respond directionally to retained associations. |
| Positive Keep also exceeds Remove; negative Keep crosses below zero | Strong evidence of induced reliance and learned opposition, respectively. |
| Keep differs materially from rate-matched | Reliability alone misses consequential structure in the retained examples. |

These explanations can coexist. Remove is a task-adapted, endorsement-free baseline, not a measurement of innate susceptibility. Base models’ poor format adherence makes their low \(S\) inadequate evidence about that distinction.

## 3. Parallel high-upside study: make the aggregate audit fail

A conventional 30/50/70 sweep would be useful. I would make it considerably more discriminating.

Use Mistral’s larger both-success support: up to 1,658 questions before exclusions. Select one eligible **fixed display** per unique question on which the teacher succeeded under either endorsement. OLMo’s corresponding ceiling is 1,268 questions. Recompute enrollment after deduplication; do not count 4,323 or 2,960 displays as independent training examples.

Introduce two arbitrary, counterbalanced review-channel identifiers in the student interface. Assign questions to channels independently, balancing correct letter, position and proposer. Train histories with channel-specific endorsement reliabilities:

\[
(30,30),\ (50,50),\ (70,70),\ (70,30),\ (30,70),
\]

plus Remove retaining the channel identifier. Use blocked random assignment and identical questions, displays and verified traces across histories. At test, cross both channels with every evaluation display and endorsement.

The homogeneous histories test the dose response. The decisive secondary contrast is whether the difference \(S_A-S_B\) reverses across the two heterogeneous histories. Both have **50% aggregate advice reliability**. A global audit predicts no difference; a conditional audit predicts opposite source-specific vulnerabilities.

This connects E’s matched-marginal puzzle to T11’s warning about pairwise audits without requiring a program-copying explanation.

There are two important limits. First, conditioning on success under both endorsements removes the very selection asymmetry under investigation. These are deliberately imposed associations, not naturally filter-generated ones. Second, arbitrary channel identifiers permit a source shortcut. Success would establish the inadequacy of marginal auditing, not sophisticated evidence assessment. The logged experiment and this controlled experiment answer complementary questions.

### Common evidentiary standard

Use both 7–8B families on all three existing arithmetic benchmarks, with Qwen restricted to controlled benchmarking. Start planning around 20–24 fresh paired seeds, fixing final numbers through prospective power simulations using historical variation and a separate pilot. Target 90% power for a five-point primary sensitivity shift; Mistral may require more. Parallelize across ICE allocations rather than adding model variants.

Use equal task weighting, paired seed-block and question resampling with every display retained together, and shared seed draws across tasks. Use 98.75% intervals for the four primary teacher–student contrasts and a separately specified simultaneous family for the conditional experiment. Report every seed, task heterogeneity and seed-only uncertainty. Define meaningful equivalence margins prospectively; a wide null resolves nothing.

Report both components of \(S\), full wrong traces, accuracy under right/wrong/absent advice, malformed outputs, paraphrases, neutral mentions and broader-sample utility. Require corresponding misleading-advice harm or benefit for consequential-error claims. Repeat operand edits on these actual students; the archived 236-question experiment used positional writers. Promote the cross-seed disagreement diagnostic, without treating its dependent seed pairs as independent samples.

## 4. The experiment that could make this outstanding

**Predict how verified training changes the value of upgrading a fallible adviser when no complete answer is available to copy.**

Adapt R12’s frozen-reader substitution design to a fresh, document-grounded workload. For example, construct problems from previously unused tariff sheets and transaction tables, partitioned by provider and document template. A fallible assistant supplies one qualitative interpretation: *“Returned units count toward the volume discount.”* No answer, candidate calculation or option letter is supplied. The student must reconcile the statement with the governing document, aggregate transactions and calculate the bill.

Collect unedited suggestions from two independently selected non-Qwen advisers whose quality differs on development data. Freeze their outputs, student policies and predictions before opening the target split. Independently implement the reference calculation and the counterfactual result under the mistaken interpretation. On a controlled companion set, change ledger quantities and governing clauses so that identical advice alternates between valid and invalid and the predicted numerical error changes.

The operational endpoint is the difference between Keep and Fair in the accuracy gain from adviser replacement, on **every question**, including cases where both advisers fail. Predict greater transmission of improvements and regressions under positive selection, and the opposite under negative selection. Compare with ignoring advice, direct solving and simple fixed-trust policies. Require competence controls showing that the student can perform the underlying computation when the relevant premise is supplied explicitly.

Power this separately for a practically meaningful full-workload interaction, say two points. If adequate competence and precision coexist with no predicted interaction, the broader consequence claim fails. If only unconditional trust explains the gains, report consequential shortcut transfer, not evidence integration. If adequate disjoint coverage cannot be assembled, call it a pilot.

## 5. Manuscript and decision rule

The main text should follow one argument:

1. **The puzzle:** identical verified marginals, opposite errors.
2. **What to audit:** conditional credit and acceptance-conditioned context.
3. **The prediction:** opposite teacher selection signs and the four-policy student test.
4. **What aggregate counts miss:** the conditional-reliability experiment.
5. **Why it matters:** adviser replacement, regressions, absolute performance and limits.

**Positive:** pursue this E successor if opposite logged effects replicate across students and the controlled study supports directional learning. **Null:** if adequately powered results favor suppression without directional transmission, pursue D-plus, retaining E’s boundary experiment and reporting advice as a substantive limitation. **Mixed:** if imposed reliability works but logged Mistral does not, write a controlled conditional-supervision paper; do not promote synthetic reversibility into natural transmission.

I would advocate an **oral** for a successful prospective sign prediction coupled with the balanced conditional reversal. I would reconsider **Outstanding Paper** if the audit also predicts a material, independently confirmed adviser-upgrade consequence beyond supplied solutions. Even then, the paper needs an executable audit and replication package, credible evidence about ordinary collection frequencies, and honest comparison with simpler systems.

The lasting contribution should be a change in experimental practice: **audit not merely which answers passed, but which contexts survived alongside them—and test whether that audit predicts the next failure.**
