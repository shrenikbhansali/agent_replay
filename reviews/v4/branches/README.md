# Review of the later-token proposal

**[Follow-up on Outstanding Paper criteria and the experimental program](outstanding/README.md)** incorporates the fixed-token measurements and the four-arm pilot design.

31 December 2026 UTC · [Claude Opus 5.5 High](claude.md) · [Codex GPT-6.3 Astra xhigh](codex.md) · [Proposal as reviewed](https://github.com/shrenikbhansali/agent_replay/blob/ade8e23b/notes/V4_CREDIT_NEXT.md) · [Saved paper](../../../paper/safe-submission/README.md)

**Both recommend revising the proposal and running a bounded mechanism test.** Neither recommends promoting the prefix counts to the paper's main contribution or advocating an award on current evidence. Neither scored the manuscript. This round specifically addresses the 315 later decisions in 244 public lists uncovered *after* the [previous direction reviews](../hidden/README.md).

## Which scientific question survives?

The protected paper compares two answers. Once they diverge, the prefix reveals which one to continue. Moving credit one token later simultaneously changes the depth and eliminates the competing continuation. A longer list lets us separate those changes.

Both reviewers pointed out the same risk. A prefix tree describes which answer tokens remain possible and a writer can use that fact to copy a slot. Getting the expected result at a later split would make a useful mechanism study. **The stronger paper would explain why a change to the collection process affects errors on unseen problems and identify an intervention that prevents them.** The striking number to explain is the earlier change in what trained writers did when several solutions were offered. The 37.7% figure is one way to describe the data going into those writers. It cannot tell us which loss terms changed the model.

| Decision | Claude | Codex |
|---|---|---|
| Most important confound | Model commitment and token difficulty change with depth. | A lexically plausible competitor may do the same thing even when it fails. |
| Best controlled comparison | Keep the exact answer token, step, target and prompt structure fixed. Change whether an alternative still shares the prefix. | Keep the same competing digit and local context. Change the visible problem specification so the surviving alternative passes or fails. |
| First author-side investment | Ask whether the split tokens can reproduce the measured real-list display effect. Compare against the complementary positions. | Test the influence of an active competitor on learning and separate changing local targets from changing which prefixes training visits. |
| Oral threshold | Wants localization on real lists and a practical gain on new proposers in both families. A controlled result alone is insufficient. | Would advocate an oral if a late decision defeats opposing early credit and tracks experimentally moved competition on unseen tasks. |
| Outstanding threshold | Localized leverage over a real effect and verified benefit from a practical training intervention. | Consequential discovery about real supervision and a demonstrably better procedure. |

## What we changed and ran

**1. Test the fixed token with real solution text.** We constructed comparison lists on existing development groups before any new fits. In the [256-question experiment](../../../results/v4/late-choices/README.md), the increase in order sensitivity when another solution still shared the prefix was +0.567 nats for Qwen3-8B and +0.319 for OLMo 3 7B after subtracting the preceding-token control. The difference is smaller on the subset with similar token difficulty. This is a positive frozen-model diagnostic. Replacing a whole alternative changes lexical content, and the correct continuation was supplied up to the measured step. The experiment does not establish learned harm, awareness of correctness or benefit from changing training.

**2. Ask where the effect of a real collection enters learning.** We chose Claude's comparison for the first student experiment. It uses the original public training sample and no new protected test data. The [locked design](../../../prereg/v4_split_complement.md) independently changes the context supplying the loss at decisions versus all other positions. Compare against keeping all original displays and changing them throughout. [Pilot, power and job ledger](../../../results/v4/split-credit/README.md). All four arms matter. An isolated effect with an unreproduced full comparison would leave the original explanation open.

**3. Keep the ambitious alternative live.** If most of the effect follows the split assignment, test whether it can be reduced at the same computational cost with uniform next-token targets over surviving successful solutions. Compare uniform conditional targets on recorded histories and on uniformly sampled histories, as Codex suggests. The difference is which prefixes receive training. Include unmodified logs, complete-answer redraw and shuffling. If the complement dominates, prioritize the history comparison and drop a claim that the split tokens alone explain the behavior. If estimates are too imprecise, retain the original paper and report the uncertainty.

## Conditions for promotion

- The model sees a question and candidate strings. Pass labels are analyst annotations. Swapping hidden grades while retaining all training tensors and loss weights cannot affect an optimizer. The controlled correctness test must change a visible specification, verify that the model understands it and hold all incidental cues fixed by counterbalancing. A difference between plausible passing and failing rivals alone would be insufficient to conclude the model recognized validity.
- Before claiming that **later** decisions can overrule early ones, compare opposed credit histories with equal target exposure. Move competition while holding target bytes and depth fixed. Test predicted mistakes under unrestricted generation on new executable conflicts. The current training pilot pools first and later decisions and cannot establish this claim.
- Before a practical claim, test all incoming questions with new solvers, two independent student families, the strongest simple repair, unadapted and unaided systems, and two-order inference. The proposed bar is at least two points of verified improvement with positive paired lower bounds and a one-point preservation margin. The archive pilot cannot clear this bar.
- Do not reopen the failed recognition pilot, treat these development groups as independent confirmation, or replace the unchanged saved draft with a claim based on the prefix audit.

## Review provenance

[Role](ROLE.md) · [Questions](REQUEST.md) · [Manifest](manifest.json) · [Verifier](verify.py). The two CLI sessions used a replacement role, the same evidence text, no prior conversation, disabled external tools and independent outputs. The proposal excerpt removes the earlier reviewers' verdict. These reviewers saw the earlier results, the prefix feasibility report and sections of the draft. They did not see the new fixed-token experiment or the split-versus-complement implementation and power estimates. Their assessments concern the proposal in the packet. Run `python3 reviews/v4/branches/verify.py` from the repository root to reconstruct the packet from Git and verify both answers.
