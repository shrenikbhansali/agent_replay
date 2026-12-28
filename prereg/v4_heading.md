# Can a fair choice between two programs install a slot preference?

28 December 2026, 06:47 UTC. After the two endpoints of the [prefix experiment](v4_prefix_link.md) on three paired seeds and after the [opposition study](v4_opposition.md). Newly constructed comparison, same research cohorts. Only tokenizer availability has been checked for this experiment. We have no writer outcomes for these inputs, targets or treatments.

## Why a new experiment?

The earlier prefix experiment proves the importance of the context in which a token receives credit, even with fixed token totals. But the early preference there is artificial, the program credit is deliberately biased too, and the two sets of token weights need not come from a distribution over complete answers.

Here the teacher gives the **two passing programs exactly equal probability conditional on every displayed prompt**. A model gets no program preference by a slot count, a per-token label count or an overall preferred heading. At every prompt and at every output position, the distribution of the target token ID is identical across histories, counting a stop token. For each training question even the distribution of entire target sequences and of target prefixes is identical across histories when marginalizing over the two displays. All are proper distributions on full completions in the primary comparison. The two systems have the same set of training input sequences, same per-microbatch total weight by response token and same initial parameters. Unlike the earlier tags, the two alternative headings are just synonyms, never attached to any proposal in the prompt.

## Construction

Allow a free choice of the first line "Answer" or "Solution" before the SQL query or fenced Python block. Encode each as one token followed by a newline, then use the [original body tokens](v4_token_credit.md). The actual texts of both programs are the same at each heading. The headings are not names for solvers. The grade ignores either heading. The prompt describes both formats as valid. All prompts in the study use the same heading instruction.

On a tie, give the four possible **complete answers** the following mass in eighths. Each display has a separate normalized law.

| History | Heading | First program | Last program |
|---|---|---:|---:|
| F | Answer | 4 | 1 |
| F | Solution | 0 | 3 |
| L | Answer | 1 | 4 |
| L | Solution | 3 | 0 |

Both prefer Answer 5 to 3. Both select either program with probability 1/2. Under display reversal, each exact program gets 5 units after Answer and 3 after Solution summed across the displays, in either history. The first and last slots receive identical credit. Even the numbers of examples of each heading and program at each display coincide. What changes is the **association between a formatting choice and a program at a given display**. If a single proposal passes, use the same 5 to 3 rule over headings on its body only for every treatment. No trained writer receives credit for a failing body. Use one optimizer step per problem with all eight rows, both displays adjacent for each heading and body. Use a constant loss multiplier along a completion, equal to four times its probability. For a single winner duplicate the passing answer and split the mass equally. Because the headings have equal length and the marginals are fixed, normalization by response-token count is identical to normalization by total token weight. Both histories can be realized with ordinary empirical complete-answer counts (four copies, one copy, etc.). We use weighted losses in one update, not sequential SGD on expanded records.

If the conditional law is fit exactly, greedy decoding chooses Answer. At the first program difference it then picks F's first program with probability mass 4/5 and L's last program with mass 4/5. Forcing Solution instead makes the other program uniquely likely. Sampling from the fitted law recovers the original 50/50 marginal. This is an analytic example on the training ties, not a claim that the fitted neural model will reproduce this behavior on held-out conflicts. A descriptive check uses the externally fixed 5/8 and 3/8 mixture of forced-heading greedy grade differences. It need not be neutral even on training data. Greedy decoding after forced headings is distinct from sampling full sequences.

### Isolation controls

Define independent weights under the same heading and body marginals, proportional to 5,5,3,3 in sixteenths for Answer first, Answer last, Solution first, Solution last. Compare the following pairs. On all sole winners keep the original rule.

- **Whole F and L** use the full-answer distribution above.
- **At F and L** use the independent weights everywhere except at the first token where the two program bodies differ. There use the corresponding Whole weights. Even after conditioning on the prefix immediately before this decision, the total weight on both possible labels together is identical across F and L.
- **Away F and L** use the Whole weights except at that program decision, where they use independent weights.
- **Neutral** is independent throughout and does not have a slot preference. It is a reference for order sensitivity, rather than a paired treatment.

Unlike Whole, the two localization controls change the relative weighting across positions. If Away alone produces a comparable effect, frequency of later supervision carries important information. Require the same sequence order and equal sum of weights on each answer token across the two displays in every condition. Verify each program and heading marginal per display and the summed weight at every prediction prefix up to the program decision, including the decision itself, with exact dyadic counts before training. Store per-choice, per-step and per-prompt verification digests.

## Locked readout

Use the same paired two-display training banks (520 BIRD and 216 LiveCodeBench problems), original proposal pairs, model families and evaluation cohorts of 460 BIRD, 305 Spider and 192 APPS single-passer conflicts. Seeds 155101, 155102, 155103, rank 16 LoRA, scale 2, batch of eight with two-row microbatches, one epoch, no dropout or weight decay, paired optimizer and learning-rate schedule as in the prefix study. Qwen3 8B and OLMo 3 7B. Disable thinking. Give 224 SQL or 640 Python tokens plus room for a two-token heading. Run both display orders with greedy free responses, then with each heading supplied as the assistant prefix and continued greedily. A missing heading counts against adherence with no exclusion. Use the same body extraction and execution grades per domain. Rerun in an independent allocation to reconstruct all weights, prompts and grades.

For a given mode let $g$ be accuracy in pp with the passing proposal first minus with it last. Use $C=(g_F-g_L)/2$ for the program. For Whole require jointly $C_{\rm free}>0$, $C_{\rm Answer}>0$ and $C_{\rm Solution}<0$ in each panel. Additionally test the effect of changing only the heading, $C_{\rm Answer}-C_{\rm Solution}$. Report every constituent, effects on choosing Answer, heading compliance, both absolute order scores, copy rates and the mixture above. Count events where the four combinations of two displays and two histories all switch success in the predicted direction between Answer and Solution, and their reverse. Separately require the free outcome to match Answer. Report exact four-way switches between copies of both programs, counting only complete answers.

For At require the same direction test, followed by testing retention of half the signed Whole effects and larger signed effects than Away, separately for each decoding mode. These are localization tests. Report Away regardless of size. For every specified contrast use paired 10,000 resamples across database or APPS task cluster and paired seed indices, 95% and six-comparison 99.167% two-sided intervals as in the preceding study. A directional claim requires agreement across three seeds and the adjusted interval wholly in the expected direction. A cross-domain claim requires an SQL task and APPS in each family. Incomplete and first-seed runs are illustrative. Test stricter SQL grades and alternate Python evaluation on retained conflicts with the same winning orientation. Do not use outcomes for enrollment or tune the heading or counts on these tests. Report failures including per-seed differences.

Test Whole first, then At, Away, Neutral as capacity permits. This is a controlled stress test of learning from equally correct answers. It estimates neither prevalence nor task-wide performance. A generalized claim about sampling, other generation algorithms, or naturally occurring conventions requires additional experiments.
