# Independent read for ACL

> **Superseded on 24 December.** [Start the current research and paper handoff](../../ANTIGRAVITY_START_HERE.md). Antigravity now owns the campaign. All earlier assignments below are historical.

## Archived instructions

Assigned 22 December 2026, 19:30 UTC. Codex is running the experiments. This is a separate, one-time reviewer role. Start now and write the first pass promptly so there is time to act on it. Ignore all older experimental assignments, in particular AGY_CHECKIN1.md and the STE queue. If a second person has already claimed this review in the output file, do not duplicate it.

## Question

Which single claim about how agents update from their own successes would a skeptical ACL reviewer find both new and established? Try hard to invalidate it. Give an independent recommendation, even if it implies changing the project. Treat all new results as development. Judge scientific value, competing explanations and what a practitioner could do with fewer assumptions. Resist relying on large numbers, dramatic example cases, names of treatments or the number of studies.

## Inputs

Read the following under /storage/ice1/7/0/sbhansali8/auto/research. Form an initial assessment from study notes before reading the direction memo.

* [Who gets approved](../../notes/1000_pilot.md), [controlled replay](../../notes/1012_pilot.md), [one trial](../../notes/1030_pilot.md), [what the next learner inherits](../../notes/1035_pilot.md), [own feedback over time](../../notes/1049_pilot.md), [deployment controls](../../notes/1053_pilot.md), [forecasts](../../notes/1051_pilot.md) and [learning from retry](../../notes/1061_pilot.md).
* [Train task](../../notes/1059_pilot.md), [intervention](../../notes/1060_pilot.md), [same number of positive examples](../../notes/1062_pilot.md), [harder test](../../notes/1064_pilot.md). [Mapping standard](../../notes/1065_pre.md), [native server](../../notes/1065_pilot.md), [task](../../notes/1066_pre.md), first acquisition fits (local file `results/program/1066/opening.json`) and [credit test](../../notes/1067_pre.md). If 1066 or 1067 pilot notes have since appeared, use them too. A matched versus mixed acquisition comparison alone cannot test which past actions get credit.
* [Negative natural edit result](../../notes/1018_pilot.md), [instruction wording](../../notes/1055_pilot.md). Then [research direction](../../CX_DIRECTION.md), [related work already found](../../notes/CX_RELATED.md), and the independent original reviews in [Check-in 1](../checkin1/README.md). Optional inspection of the treatment and scorer code linked in these specific studies is welcome. Use only those development studies and summaries for local analysis. No searches of raw datasets, new populations or other result trees.

## Deliverable

Use **only** `notes/AG_INDEPENDENT_REVIEW.md` for work and findings. Put a UTC timestamp and status at the top. Mark it complete when finished. Include the following.

1. Write the strongest true one-sentence claim and the most persuasive argument for rejecting it. Explain the precise gap between closed-loop deployment effects, changing training examples and estimating the effect of selecting successes. Give one falsifying observation. Consider variation between histories, what pairing at evaluation really buys, any access to privileged information, ceilings, leakage and the value of a single attempt.
2. Independently look for the closest published predecessors and preprints using public sources. Prioritize papers that could already contain the main intervention or causal claim. Check primary full texts, year and publication status. Give direct URLs, sections and a compact table of exactly what's shared, what differs, and which statements should be dropped. Address counterfactual augmentation, group distribution balancing, selective labels or rejection sampling, response relabeling after recovery, and learning from tool interface changes. Do not send unpublished text, local paths, data or scores to outside systems. Public topic keywords suffice. Flag anything you cannot verify.
3. Recommend **one decisive low-cost control** and **one ambitious external-validity experiment**. For each, give an actionable design, competing predictions, accessible information, strongest trivial baseline, scoring and a decision rule for dropping the idea. Explain which existing runs can already answer it. A useful challenge is whether the learner can identify interchangeable contexts from the ordinary log without a supplied translator, a privileged ID or a correctness oracle at deployment.
4. Give your paper choice and three concrete objections a senior reviewer would raise in order of severity. Which experiments should be omitted even if they look impressive? Keep the main recommendation under 1,500 words, excluding citations and technical notes.

No Slurm, GPUs, external write operations, model calls, heavy login-node analyses, edits to drafts, other files or changing jobs. No need to wait on later experiments. Codex will read the review as work proceeds.
