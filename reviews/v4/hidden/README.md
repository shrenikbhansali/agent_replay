# Can the history of a verified collection predict the mistakes it teaches?

31 December 2026 UTC · [Claude Opus 5.5 High](claude.md) · [Codex GPT-6.3 Astra xhigh](codex.md) · [Proposal](PROPOSAL.md) · [Decision test](../../../prereg/v4_pairing_probe.md)

**Both reviewers keep the [one-token paper](../../../paper/safe-submission/README.md) in front.** Neither would promote the new selector findings to the headline or advocate special recognition for the combined evidence today. Both want an experiment that separates a teacher's tendency to switch answers from a student's tendency to inherit its mistakes. They assessed a direction from an opening and results packet. They did not re-score the full paper. The [earlier oral and spotlight assessments](../campaign/spotlight/README.md) concerned hypothetical successes in a different research plan.

## What moves the decision?

| Issue | Claude | Codex | Decision |
|---|---|---|---|
| Most informative new result | Qwen3-14B's large response to reversing the numerals repeats on code and math. | A historical correction loses in all six cells while averaging two ordinary orders gains in all six. | Keep the failure to predict as a boundary. Reversed numbering confounds how people interpret a position and an identifier. |
| First inexpensive test | Predict **accepted position** from unordered features above a count-preserving permutation. | Predict **switch direction** beyond length, format, source and difficulty on new problems and proposers. | Run both on disjoint GenSelect groups under ordinary numbering. This only tests new questions within one screened distribution. Cross-proposer execution is a distinct hurdle. |
| Stronger causal test | Index prediction and teacher-specific errors, ≥3 pp, including a consistency filter and pooling. | Byte-identical writers and execution on all incoming problems, ≥2 pp, including an unseen proposer mix. | Favor writing as the primary endpoint. Copying a changed index is a direct training target. Writer errors under changed proposals test a consequence. |
| High ceiling | Intervene on the first divergent token at observed prevalence in a real pipeline, outperforming routine fixes. | Repair predictable failures after replacement and recover the effect by changing just the context at that token. | Compare loss on the same target under different presentations at that step versus all later steps. Preserve ordinary full shuffling and two-order inference as competitors. |

## Why 215 versus 215 cannot carry the paper

OLMo 3.1 32B selected the correct program in either order on 182 APPS problems, missed in both on 21 and switched in each direction on 33. Ordinary identity disagreement already detects all 66 switches (24.5%). A one-display collector choosing order by a fair coin and keeping only passes expects **182 + 33 = 215 accepted pairs**. Only 33/215 (15.3% of expected accepts) come from questions for which acceptance forces one display. The rest succeed in either order. This is a description of the pool. It gives no student effect size. Just 17 of 269 sole successes came from the weaker proposer.

This distinction matters for novelty. [Judging the Judges](https://arxiv.org/abs/2406.07791) already distinguishes positional consistency and preference fairness. [A, B, C, or Stable?](https://arxiv.org/abs/2608.11947) compares accuracy with order sensitivity in multiple-choice evaluation. [PriDe](https://arxiv.org/abs/2309.03882) addresses option-ID preferences. These checks were separate from the review packet. The open scientific question is whether **which correct solution occupies a slot during learning** determines future errors after we hold the total credit to that slot fixed.

## Where I would amend the advice

1. Claude's AUC rule is coherent for raw AUC against 0.5. A difference from a permutation has null zero. We compare raw AUC with 0.5 and separately with the refitted null. High balanced accuracy on switchers alone could still leave only a small signal in accepted records.
2. The paper already includes partial answers to two suggestions that went beyond the packet. [The released-list experiment](../../../paper/extensions/training/lists.tex) already changes one token on training ties. Its changes in the order gap are small and sign-inconsistent. A proposal to repeat that procedure on the same population needs a new estimand. [The inference exchange](../../../paper/branch/decoding.tex) is already on p. 26. Restore the comparison to the main text with its symmetric control.
3. A consistency filter changes membership. Evaluate it at matched cost in a separate policy comparison. It cannot hold the same questions fixed when it deletes switchers. Likewise, symmetric pooling of the two orders cannot have a “failing order.” Measure the teacher-specific error in one order, then absolute task error after pooling.
4. Keep the full counted workload as denominator. If there is a convincing signal, randomize only the assignment of selected-solution positions within strata covering proposer, list length, success pattern up to permutation and length. Preserve stems, answer bytes, remaining candidates, tie policy, target weights and update order. Distinguish logged versus count-preserving reassignment from the stronger test within two already balanced arms. Report assignment support, independent collections, paired fits and clustered question uncertainty. No causal claim about the records that were rejected.

### Suggested main-text insertion after the training result

> Can we redirect the error once the model has learned it? We decoded the same problem in both orders. At the first token where the proposed programs differ, we exchanged the tokens the writer was about to emit, then let it finish in its original context. Of 7,002 pairs with one success and one failure, 6,905 traded grades. Waiting one more token reduced that count to 357. The exchange also worked after symmetric training. On matched cases where both methods copied both proposals and the grades differed, it succeeded in 2,196 of 2,221 comparisons with opposed credit and 2,202 with symmetric credit. The training rule changed how often the writer entered this situation. Once there, either writer could be redirected.

These are repeated fit–problem comparisons. The 456 of 957 figure in the abstract counts distinct questions with an event in at least one fit. The previous main text and both preserved PDFs remain unchanged.

## Review integrity

[Role](ROLE.md) · [Questions](REQUEST.md) · [Manifest](manifest.json). Two separate CLI sessions, replacement reviewer instructions, no external tools or conversation history. Both received identical text including the new proposal, the opening of the safe draft, D0 results through the last empirical section, the development tables and the first part of the existing prior-art memo. Run `python3 reviews/v4/hidden/verify.py` from the repository root to check the packet, responses and decoding counts. SHA-256 digests cover source files, the common packet, provider-specific input and responses. Each response is preserved as received with final whitespace normalized. No raw CLI traces, credentials or record-level data are included.
