# Which version should we submit?

**Keep [D, the expanded One Token paper](../../../paper/safe-submission/README.md), as the submission choice.** [E, What Do Models Learn When Every Demonstration Is Correct?](anonymous.pdf), scored **4/5 from Codex and 3/5 from Claude** on the first blind read. D scored 4 and 3.5. E missed the agreed threshold of two blind 4s. Neither historical reviewer endorsed either paper for Outstanding Paper.

**Build the next revision around E's question.** Both historical readers picked E for the strongest idea, D for the strongest evidence and [R12, Who Benefits from a Better Solver?](../../../paper/v3/upgrade.pdf), for the clearest writing. They disagreed on whether E already connects its two halves tightly enough to displace D.

## Historical judgments, scored separately

| Reader | D soundness / excitement / overall | E soundness / excitement / overall | Would submit | Would champion for an oral | Outstanding |
|---|---|---|---|---|---|
| [Codex](historical-codex.md) | 4.5 / 4 / **4** | 4 / 4.5 / **4.5** | E, narrowly | E | Neither |
| [Claude](historical-claude.md) | 4 / 3.5 / **4** | 3.5 / 4 / **3.5** | D | Neither, D closer | Neither |

Codex would advocate accepting both papers. It ranks E, D, R12, [T11](../../../paper/relay/relay.pdf), then [B](../../../paper/one-token/branch.pdf). Claude would advocate D for the main conference and considers E borderline. Claude supplied a strict order only for D and E. Its historical 4 for D does **not** replace the original blind 3.5. The [earlier strategy round](../outstanding/README.md) called D a clear oral after seeing its history. Today's independent read of the archive shows why we should avoid describing that earlier advice as a standing consensus.

## Why the readings diverge

E asks whether a verifier can leave enough information in the pairing of context and correct answers to predict mistakes on fresh problems. **Codex values the new prediction.** Even when the globally less favored program and the favored tag stay fixed, changing the credit distribution can flip the program preferred after that tag. All six means changed sign as predicted. Five of six panels passed the stricter seed criterion. Matched conditional odds failed to predict matched effect sizes. A simple additive rule also predicts those signs.

**Claude wants the prediction to explain the student.** When suggestions initially have 50% reliability on GSM8K, retaining only correct teacher choices changes reliability to 70.07% with OLMo and 41.55% with Mistral. E tested students from the positive teacher only. Relative to rerandomizing suggestions on the same accepted examples, preserving them increased sensitivity to a specific wrong number by 13.25 points for Qwen and 14.06 for OLMo. Yet students trained without suggestions also proved sensitive. Neither family established a difference between preserving suggestions and omitting them. That leaves two explanations open. Students might track the direction of the retained association, or randomization might actively train them to ignore advice.

This matters for practice. Rerandomizing buys roughly ten accuracy points under misleading advice and costs roughly ten under helpful advice. In the broader 768-question evaluation, executing the stronger proposal still wins. The advice intervention changes which mistakes the model makes. Evidence for a net improvement on an ordinary workload remains weak.

## What to carry forward

1. **Use E's matched-count example and moving boundary to open the paper.** State the greedy-decoding condition. Restore D's two-by-two experiment that independently varies credit at the first differing token and on later tokens. Show the distinction between redirecting and disrupting an answer. Our [post-review reconstruction](CHECKS.md) found that a later token exchange turned 4,524 of 7,002 unequal pairs into two failures. Preserve the failed update-matching tests.
2. **Restore the transfer evidence.** D's cross-family student inherits a preference through checked calculations. T11's [factorial comparison](../../../paper/relay/hybrid.tex) estimates contributions of 21.7 points from tied examples and 7.4 from examples with a single passing answer. Report the failed joint criterion alongside these effects. That study concerns position and a selected judge. It cannot establish the effect of user advice. The operand edit also concerns positional training.
3. **Show what the intervention changes for users.** Retain E's helpful versus misleading trade-off. Codex singled out E's excess disagreement across training policies over variation among seeds. With advice the differences are 4.23 and 4.82 points, compared with 0.53 and 0.74 without. Restore D's paired public-list reversal and distractor comparison. Both reviewers would move the exploratory 139-list pilot out of the central argument. Keep the null and whole-workload results visible.
4. **Follow R12's structure.** Begin with one consequential decision, isolate what changes, then show performance over the whole workload against a simple alternative. Keep the earlier ranking and preference papers distinct. Their results answer different questions.

## One question that could change the decision

**If a teacher's verified choices favor misleading suggestions, will a student learn the reverse preference?** The two reports propose complementary ways to test this. No new training was launched for this review.

* [Codex](historical-codex.md) proposes the natural negative case. Use the recorded Mistral choices, freeze its retained problems and targets, and train matched Keep and Redraw students. Preserve Remove as a reference. Predict a negative Keep minus Redraw contrast for both student families on fresh conflicts. Evaluate the existing OLMo-derived students on the same conflicts. This needs a new prospective protocol because the original [eligibility rule](../../../prereg/v4_suggestion.md) explicitly stopped Mistral's student arm.
* [Claude](historical-claude.md) proposes varying reliability within one teacher. First check support for successful choices under both suggestions at fixed problem, order, labels and target. On that common subset, assign 30%, 50% and 70% correct suggestions with five paired seeds. This controls for teacher identity and example selection. It tests an imposed association on a selected population. It cannot estimate how often that association arises naturally.

I would prioritize the within-teacher comparison for interpretation and the natural negative arm for external validation. Compare each with the same no-suggestion training control. Freeze the predicted signs, uncertainty bounds, minimum meaningful effect and fresh test split before fitting. Report specific erroneous traces, output validity and accuracy under both helpful and misleading advice. A monotone response with a resolved negative contrast below 50%, replicated on Mistral, would connect the data audit to a new student prediction. If both low-reliability arms converge despite adequate precision, frame rerandomization as a way of reducing deference and retain D's causal argument. An imprecise null leaves the question open.

## What the blind readers saw

Each reviewer saw the [same anonymous 22-page manuscript](anonymous.pdf) from [32d4954e](https://github.com/shrenikbhansali/agent_replay/tree/32d4954ea09aa31d1e777e34f1231658c0317c84), rendered pages 1–8 and extracted text for every page. Both received the [reviewer instructions](../REVIEWER.md) and [request](../REQUEST.md) used for the [expanded training paper](../extensions/README.md). They received no code or data supplement, archive, prior reports, target scores or author response. These are independent simulated ACL first reads. They cannot establish a venue outcome or reproduce the experiments.

| Draft | Reviewer | Soundness | Excitement | Overall | Confidence | Reproducibility |
|---|---|---:|---:|---:|---:|---:|
| E | [Codex](blind-codex.md) | 4 | 4 | **4** | 4 | 3 |
| E | [Claude](blind-claude.md) | 3.5 | 2.5 | **3** | 4 | 3 |
| D | [Codex, prior review](../extensions/training/codex-initial.md) | 4 | 4.5 | **4** | 4 | 3 |
| D | [Claude, prior review](../extensions/training/claude-initial.md) | 4 | 3 | **3.5** | 4 | 3 |

Both readers gave E half a point less for excitement. Codex valued the exact matched controls, the transfer to conflicts and the opposing effects of advice quality. It found high oral potential. Claude saw a careful existence study and limited oral potential. For Claude, the small intervention on public data and the failure to beat practical alternatives leave a gap between the strength of the controlled examples and the significance of the conclusion. These are individual judgments on different manuscripts, with no estimate of reviewer variability.

Both readers caught the same mislabeled subset in §2. The [working manuscript](../../../paper/correct/README.md) corrects the sentence. The [checks](CHECKS.md) separate the 2,106 switches from the 1,854 exact-copy switches and resolve several other questions from the reviews. Neither the corrected manuscript nor the extra analysis received a score.

## Historical review protocol

Both blind reviews finished before the archive sessions began. Each provider used three new sessions to survey E alongside the first eight extracted pages of every entry in the [34-version archive](ARCHIVE.md). Those entries include related manuscripts, interim drafts and a long record of shared experiments. They are not independent studies. Drafts appearing in multiple renderings were generally counted once. The initial anonymous calculation manuscript and its corrected copy are tracked separately.

| Historical material | Codex | Claude |
|---|---|---|
| Continual learning through upgrades, 12 versions | [Memo](origins-codex.md) | [Memo](origins-claude.md) |
| Credit assignment and distillation, 13 versions | [Memo](training-codex.md) | [Memo](training-claude.md) |
| Related evaluation and preferences, 9 versions | [Memo](parallel-codex.md) | [Memo](parallel-claude.md) |
| Final comparison | [Review](historical-codex.md) | [Review](historical-claude.md) |

One final independent session per provider received its own three memos, complete texts of B, R12, T11, D and E, and the first eight rendered pages of D and E. The two providers saw D and E in opposite orders. Neither saw any blind review, prior score, author response or the other provider's conclusions. The historical sessions knew that E was the current manuscript. Their ratings are comparisons, separate from first-read scores. The memos record preliminary impressions based on limited pages and can disagree with the final reviews.

The same two models ran throughout, Codex `gpt-6.3-astra` at xhigh and Claude `claude-opus-5-5` at high. Each CLI ran in its own temporary directory with replacement instructions. Claude had no enabled tools. Codex ran with web search disabled and used no tools. The archive includes the final texts of all ten successful sessions. No second attempt at scoring or rebuttal was used.

[Historical reviewer role](ROLE.md) · [Survey request](SURVEY.md) · [Decision request](DECISION.md) · [Offline packet builder](packets.py) · [Checksums, versions and times in UTC](manifest.json)

With Git history at the reviewed commit and the same Poppler rendering tools, run `python3 reviews/v4/correct/check.py` at the repository root to rebuild and verify the packets and check published aggregate counts. It makes no model calls. The upload encodings differ between CLIs. The underlying blind text and images match byte for byte.
