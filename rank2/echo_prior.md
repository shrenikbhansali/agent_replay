# Can a second checkpoint catch a repeated mistake?

## What remains open

The narrow claim worth testing is whether changing **only who fills the two roles** changes correct releases at fixed service. The direct answer is generated without the slate. Each checker separately ranks the same third-party candidates, without the direct answer as an extra candidate or a reference. Both answers, including their wrong strings, stay fixed on each item. Uniformly using the diagonal or its complement preserves the entire submitted-question distribution in each role. The [registered rule](../prereg/rank2_echo.md) also equalizes expected throughput in each ordered cell. The served questions can differ, an intended part of the decision.

I found no exact precedent combining this intervention, external bank, conditional wrong-answer reassignment and per-cell service quota. An unqualified claim that judges favor answers they would generate, that different models sometimes check each other better, or that shared errors make agreement unsafe would duplicate prior work. The results can concern these checkpoints, tasks and recorded strings. They cannot establish independence across model families, intentional favoritism, common reasoning, or the truth of an answer rejected by exact match.

## Strongest challenges to priority

| Primary source | What the study already establishes or tests |
|---|---|
| [Han, Yang & Li (2026 preprint), Fig. 4, Tables 7–9, Apps. E.3, E.6–7](https://arxiv.org/pdf/2609.34864#page=9) | **Closest conceptual match.** GPT and Gemini rate both models' answers in fresh, source-neutral contexts. Ratings track the evaluator's own answer. They distinguish same versus different wrong answers, stratify by reference-model difficulty, compare cross versus self discrimination, and test picking one of the two solvers' answers. Our slate consists of third-party outputs. A direct solution can occur there only by coincidence. The target is the decision to release an externally generated answer. |
| [Krumdick et al. (COLM 2026), Fig. 1, Table 4 and Fig. 4](https://arxiv.org/pdf/2503.05061#page=8) | Single and pairwise judging compared with human judgments conditional on whether the judge solved the item, with absent, self-generated and human references. Also contrast false acceptance on own versus others' responses. A result conditional only on failed direct solves is weak novelty. |
| [Roytburg et al. (ICML 2026), §5.1 and App. I, Table 20](https://arxiv.org/pdf/2601.22548#page=26) | Compare judges' own responses with other generators' responses matched on question and oracle outcome. A robustness check also fixes the final wrong answer while varying its reasoning. This directly challenges reading errors on hard items as self-preference. Here the reassignment holds error positions fixed and varies *which* wrong string each one receives. Compare [Chen et al., Fig. 6](https://arxiv.org/pdf/2504.03846) on harmful self-preference, key chen2025prefer already in visibility_prior.bib. |
| [Lu et al. (ICLR 2026), §5.3, Fig. 5](https://openreview.net/pdf?id=Hv5hDfbhuB#page=6) | Their four families of three models each yield 24 ordered intra-family and 108 cross-family pairs. Equal pair weights in either set balance both role identities. Mean solver–verifier solution similarity predicts false acceptance. The verifier checks solver outputs for rejection sampling. Preserving model marginals alone is an insufficient novelty claim. |
| [Selvam & Ghosh (2026 preprint), §5.2, Table 3](https://arxiv.org/pdf/2607.10626#page=6) and [Awuni et al. (2026 preprint), Eq. 1](https://arxiv.org/pdf/2609.17857#page=4) | A grounded QA study already uses a crossed three-by-three matrix and compares the matching judge with the two others on the same generated answer. It reports little evidence of a global paired error-detection recall effect. The second paper's family preference statistic uses exactly mean diagonal minus mean off-diagonal support. Neither pairing contrast is a new estimator. |
| [Kim et al. (ICML 2025), §§3–4](https://arxiv.org/pdf/2506.07962#page=4) and [Goel et al. (ICML 2025), §3](https://openreview.net/pdf?id=3Z827FtMNe#page=4) | Kim et al. measure exact agreement given both solvers are wrong and evaluate proxy labels defined by the judge's direct answers. Goel et al. study the association of model similarity with actual judgments of free-form answers, controlling for competence. Do not conflate the two protocols. |
| [Jo, Garg & Raghavan (NeurIPS 2026, author version), §§2.2–3.1](https://arxiv.org/pdf/2602.24086#page=3) | Shared-error estimates can change sharply when the null accounts for item difficulty and depends on which models enter the panel. Their multiple-choice analysis even models question–option pairs. Use the exact within-item assignment comparison and call the conditional exchange a descriptive counterfactual. |

### Generation, verification and recognition

[Li et al. (ICLR 2024), §2](https://openreview.net/pdf?id=phBS6YpTzC) test generator–validator consistency on the model's own completions. [Rodriguez et al. (COLM 2025), §§2, 4 and App. B.2](https://arxiv.org/pdf/2504.11381#page=3) already compare generator and Yes/No validator log odds on candidate answers, including TriviaQA. [Mancoridis & Hitzig (ICML 2026), §§2 and 6](https://arxiv.org/pdf/2606.30653#page=6) connect concept-level generation/evaluation consistency to vulnerability to mistakes. [Bandyopadhyay (2026 preprint), §§3–4, Tables 2–3](https://arxiv.org/pdf/2606.28050#page=4) evaluates models' own answers in context on answerable SQuAD 2.0 and HotpotQA with ten paragraphs and no yes/no items, among other datasets. The [recognition control](../prereg/rank2_recognition.md) offers a sharper test by removing all occurrences matching either recorded direct solution before comparing evidence conditions on the *same remaining slate*. This rules out an explanation limited to repositioning those two observed proposals. A different sample or decoding rule could recover other answers.

### Selective release and hallucination

- [Zhang et al. (Findings EMNLP 2023), §§3–4](https://aclanthology.org/2023.findings-emnlp.1032.pdf#page=4) identify consistently wrong generations and cross-check with another model. [Feng et al. (ACL 2024), §2.5](https://aclanthology.org/2024.acl-long.786.pdf#page=4) explicitly compare self versus other experts for abstention and test persistence under conflicting evidence.
- [Xue et al. (TMLR 2026), §§4.2, 6](https://arxiv.org/pdf/2502.15845#page=9) use **SQuAD, NQ and TriviaQA**, five models and 20 target–verifier combinations. They compare generated answers via entailment for budgeted hallucination detection. [Hamidieh et al. (ICLR 2026), §§3.2, 5.4](https://arxiv.org/pdf/2604.17112#page=4) use the gap between intra-model and cross-model semantic similarity and test selective accuracy at fixed coverages. Two direct solutions are a substantive, cheaper baseline.
- [Zhou (2026 preprint), Prop. 1 and §5.2](https://arxiv.org/pdf/2607.05904#page=3) explicitly uses independent solving followed by accepting only an exact match. False acceptance on a wrong candidate requires the same wrong answer. [Gozel (2026 preprint), §3](https://arxiv.org/pdf/2609.00088#page=4) shows code search can converge on the judge's mistaken commitment. Exact-match agreement is an established gate.
- [Kamath et al. (ACL 2020), §4.3](https://aclanthology.org/2020.acl-main.503.pdf) train correctness predictors from confidence and length on extractive QA. [Kim, Lee & Lee (EMNLP 2026), §§5.4–5.5](https://aclanthology.org/2026.emnlp-main.631.pdf#page=8) compare majority agreement against agreement plus verifier scores at fixed coverage and calibrate risk separately. Checker-only confidence, learned two-channel confidence and agreement prioritized by confidence are essential comparisons. A service quota guarantees no risk level.

## Check connecting the registered mechanism and decision

For the binary endpoint, the wrong-only reassignment permits an exact accounting of the quota contrast. This is an optional algebraic diagnostic, outside the registered test. For each ordered cell let $u$ be the unconditional checker success rate, $c,e$ the rates of correct and wrong agreements per submitted question, and $t=c+e$. The expected correct releases at service $\alpha$ are

$$
F(e)=
\begin{cases}
\alpha c/t,&t\ge\alpha,\\
c+(\alpha-t)(u-c)/(1-t),&t<\alpha.
\end{cases}
$$

Reassign whole wrong checker outputs within their eligible wrong positions separately on each question. This keeps $u,c$ fixed. Let $e'$ integrate that reassignment **before** applying the quota to the resulting cell rates. Write $w$ for Cross minus Same cell weights. Then

$$
G=\sum w F(e') + \sum w [F(e)-F(e')].
$$

The second term measures how much of the registered contrast is lost when removing the observed association of wrong selections with checker identities. It is a comparison to a label-dependent benchmark. For cells above quota under both laws, the bracket equals $-\alpha c(e-e')/(tt')$. Below quota under both laws it equals $-(1-\alpha)(u-c)(e-e')/[(1-t)(1-t')]$. For a crossing, use the displayed piecewise formula. This calculation survives unequal lexical grading of equivalent strings because only the selected candidate's grade enters.

As a check, within every solver row the change in wrong agreement sums to zero across checker columns. Hence for $m$ checkpoints the **natural** Same-minus-Cross wrong-release contrast changes by exactly $m/(m-1)$ times the registered mean matched excess against reassignment. Indeed the diagonal sum changes by $mL$ for mean matched excess $L$. The off-diagonal sum changes by $-mL$, giving $L+L/(m-1)$. The quota contrast has different cell-specific multipliers. A positive diagnostic need not imply a positive service benefit. Use the coverage and roster checks, separate checkpoint derangements, same-family exclusions and conditional opportunity counts to delimit any result. Without eligible distinct wrong answers the conditional effect is structurally zero.
