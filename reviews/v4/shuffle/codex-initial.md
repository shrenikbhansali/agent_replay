## Contribution type

Inferred: evaluation methodology, empirical analysis, and statistical theory. The contribution is a controlled stress test of multiple-choice benchmark randomization, together with a diagnostic for a particular class of departures from independent shuffling.

## Paper summary

Uniformly shuffling the options of every question preserves each model’s expected accuracy, but does it also protect the outcome of a competition conducted on one shuffled test? The paper constructs a sampler that uses one designated model’s answer frequencies across permutations, without access to grades or rival predictions, to coordinate the orders across questions. On a balanced MMLU subset, this raises Mistral Small 24B’s probability of beating five rivals outright from approximately 3.3% to 65.7%, without changing any question’s marginal distribution. The authors characterize when such reversals occur, evaluate their sensitivity across benchmarks and model rosters, and develop an exact conditional test using two additional answers per question. They prove that, for a restricted class of frequency-based samplers, victories that escape detection become increasingly unlikely when the designated model faces a fixed expected accuracy deficit.

## Summary of strengths

- **An unusually clean and informative intervention.** Section 2 and Figure 1 distinguish the distribution of each displayed question from the distribution of the complete test. Both procedures give all competitors the same file and preserve even the within-question joint distribution of their responses. Moreover, replacing the shared coin in Equation 2 with fresh coins per question recovers the independent baseline exactly. Thus one could give both procedures identical access to the designated model’s answers and attribute the difference entirely to dependence. This is substantially more informative than demonstrating sensitivity to favorable option orders.

- **The mathematical analysis explains the empirical phenomenon.** Equation 3 identifies the relevant quantity as covariance with *relative* correctness, rather than merely the target’s consistency or accuracy. Equations 4–5 provide complementary sufficient conditions and protections. I independently obtain \(157.85/(157.85+23.58^2)=0.2211\) for the pairwise-independence upper bound on MMLU-B. The finite calculations correctly avoid assuming independence between victories against different rivals. Conditioning before applying simultaneous bounds is especially important here, as Appendix B.1 explains.

- **The diagnostic is an interesting contribution in its own right.** The split-triple test in §4.1 has a simple conditional justification that accommodates heterogeneous response probabilities across questions. The connection to the sampler is substantive: the singleton and matched-pair probabilities give \(2(s-r_a^2)-2r_a(1-r_a)=2(s-r_a)\), verifying Equation 6. Appendix A then connects probability mass moved by the sampler to detectable drift, including under subsampling. The equal-frequency counterexample usefully establishes why the restrictions are necessary.

- **The empirical analysis goes well beyond a favorable example.** Tables 1 and 7–11 distinguish failure to establish a rare independent victory from failure to produce a coordinated majority. The ten-model OpenBookQA result is particularly informative. The paper also discloses the earlier grade-informed exploration that motivated choosing Mistral. The distinction between excluding questions and changing tie resolution on the same questions (§3.3, Appendix E) is excellent experimental practice. The stochastic domination argument provides meaningful robustness guarantees without pretending the worst-case bounds are necessarily attainable.

- **Clear presentation and practical implications.** The central idea comes through immediately in the introduction and Figure 1. Relative to the work described in §5, the distinctive contribution is the combination of a response-informed, marginal-preserving coupling for a shared evaluation, empirical ranking reversals, and a grade-free diagnostic linked to that coupling. Neither fixed-marginal dependence nor conditional permutation testing is itself new, but their application and connection here are compelling.

## Summary of weaknesses

1. **The practical interpretation of detection would benefit from reporting what happens specifically on winning files.** The paper correctly distinguishes the joint probability of winning without a flag from unconditional power, and its MMLU-B guarantee is strong. However, Table 2 foregrounds unconditional detection, whereas an evaluator investigating a surprising victory has a particular interest in detection conditional on that victory. The distinction is consequential elsewhere. Combining Tables 9 and 18, on six-model OpenBookQA the heads-conditional win probability is at least approximately 91.9%, while heads-conditional detection is 65.39%. Consequently,
   \[
   P(\mathrm{win}\cap\mathrm{no\ flag})
   \geq \tfrac23(0.919-0.6539)\approx 17.7\%.
   \]
   Thus roughly 29% or more of winning files escape this diagnostic, despite the reported 75.41% overall power. This is available from the appendix but not apparent from the main detection results. Likewise, Proposition 1 guarantees vanishing *joint* probability; the conditional conclusion needs an additional condition on win probability, stated clearly only near the end of Appendix A’s subsampling argument. I would sharpen the abstract accordingly.

2. **The operational specification of the exact audit is slightly weaker than its mathematical assumptions.** Sections 4.1 and 4.4 appropriately discuss comparability, and Appendix C explicitly defines the fixed-table estimand. However, running all three predictions afresh with the same nominal answering procedure does not by itself guarantee independent within-question exchanges if inference depends on the other examples in a batch. For example, separately batching the received file and each recheck file may give exchangeability of whole files without the itemwise exchangeability needed for the binomial law. Table 4 establishes that batch changes can affect choices, although it does not establish material false-positive inflation. This does not undermine the fixed-table calculations, but matters for the advertised executable audit. A concrete protocol that independently randomizes the received order’s slot within each triple before blinded inference would substantially strengthen the practical recommendation.

3. **The diagnostic comparisons leave an important gap between the principal construction and plausible alternatives.** Table 11 shows that agreement with the original display already produces a 50.88% strict-win probability on six-model MMLU-B without grades. This is particularly interesting because it can distinguish responses with equal frequencies and need not order responses monotonically by frequency. Proposition 1 therefore does not generally cover it. Appendix F evaluates detection for the grade and three-draw constructions, but not this successful grade-free alternative. Measuring that case would clarify whether the diagnostic captures a broader practically relevant behavior or primarily the statistic it was designed around. Similarly, Table 2’s outside-model comparison establishes low power for that particular reference, not a general inability of unrelated models to detect the dependence.

4. **Some secondary comparisons support narrower conclusions than their framing suggests.** The exhaustive and three-draw constructions change both the information available about answer frequencies and the feasible redistribution of probability across displays. Appendix B.2 makes the latter distinction especially clear: the three-draw rule has a maximum heads density of 1.1875 for four choices, versus 1.5 for the exhaustive rule. The observed performance difference is therefore not an estimate of the value of more accurate frequency estimation alone. The appendix appropriately qualifies its optimality statement, but the main-text heading “How many calls?” invites a stronger cost interpretation. A matched three-candidate comparison using oracle frequencies would help separate these explanations. This is a secondary issue, not a confound in the primary independent-versus-coordinated result.

## Comments, suggestions, and questions

1. **Can the authors report branch-wise bounds on the probability of an unflagged win, and corresponding conditional detection bounds, for all four benchmarks?** The existing quantities already permit useful bounds without assuming independence. Strong results beyond MMLU-B would increase my assessment of practical utility; substantial escape rates would motivate a more targeted recommendation.

2. **How should a lab organize inference to preserve the exact null when batching cannot be avoided?** Would the authors endorse independently randomizing the three inference slots per question, keeping the received-file designation hidden until after prediction? This would address my main concern about transferring the mathematical guarantee to an actual audit.

3. **What is the power against the original-display agreement procedure in Table 11?** In particular, a successful reversal with near-null detection on MMLU-B would provide a valuable empirical boundary case beyond the synthetic counterexample. High power would support broader practical relevance without extending the theorem.

4. **How much of the three-draw shortfall remains if the sampler may use the complete frequency table to rank its three sampled candidates, subject to the same marginal-preservation constraint?** This would distinguish candidate availability from information quality and make the cost analysis more informative.

I would also bring a short summary of Tables 7–8 into §3.1: the six passes for the designated model contrast with three passing rows among the other 56 target/condition combinations, including leaders. These are not independent trials or an estimate of prevalence, but the contrast helps readers appreciate how target-specific the effect is.

## Limitations

The limitations are candid and largely adequate. The authors distinguish fixed forced-choice response tables from free generation, new questions, and alternative model releases; acknowledge exhaustive enumeration costs and target access; and explicitly disclaim prevalence estimates and evidence of misconduct. The finite-sample weakness of the general theoretical bound, low power under some alternatives, sensitivity to exclusions, and possibility of undetectable dependence are all disclosed. The main omission is a sufficiently concrete account of preserving exchangeability in operational, potentially batch-dependent inference. The paper could also emphasize the distinction between auditing an arbitrary file and investigating a file selected because its outcome was surprising.

## Ratings

SOUNDNESS: 4.5
EXCITEMENT: 4

## Overall assessment

OVERALL: 4

I recommend Main Conference acceptance. The work identifies a consequential distinction in benchmark design, demonstrates a large effect under tightly controlled conditions, and develops a mathematically connected diagnostic with explicit boundaries. The combination is more valuable than either a ranking-sensitivity experiment or an application of familiar concentration inequalities alone. The questions about operational auditing and alternative samplers limit the breadth of the practical conclusions but do not invalidate the principal result. I favor Main over Findings because the conceptual lesson is broadly useful to NLP evaluators and the analysis is unusually thorough. I would reserve a higher recommendation for stronger evidence about the diagnostic across successful alternative constructions and realistic inference protocols.

## Confidence

CONFIDENCE: 4

I checked the marginal-preservation argument, variance bound, conditional test, drift and subsampling proofs, finite probability calculations as specified, and tie-resolution guarantees against the appendices. I also cross-checked several numerical implications across tables. The response histograms and executable supplement were not available for this review, so I could not independently reproduce the reported neural measurements or probability computations.

## Ethical concerns

ETHICS REVIEW: NO

The construction could be misused to influence benchmark outcomes, but the paper provides directly relevant safeguards, recommends reproducible independent randomization, and explicitly warns against interpreting a statistical flag as evidence of misconduct. The residual misuse risk does not, in my assessment, warrant a separate ethics review.
