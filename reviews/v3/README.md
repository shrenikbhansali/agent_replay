# V3 reviews · Who Benefits from a Better Solver?

[Review history](../README.md) · [V3 at 8f78d3e](https://github.com/shrenikbhansali/agent_replay/blob/8f78d3e/paper/v3/upgrade.pdf) · [Evidence and build guide](../../paper/v3/README.md) · [Reviews that led to v3](../v2/README.md) · [V4 plan and decisions](../../PAPER_V4_PLAN.md)

**27 December 2026** · The author supplied two independent reviews in conversation. These are summaries of the recommendations, with the campaign decisions recorded separately in the [v4 plan](../../PAPER_V4_PLAN.md). The suggestions and illustrative results below are research proposals.

## Agent 1 · What can a verifier leave unspecified?

When multiple outputs pass, the choice of which one to reward can teach a preference for position, source, length or derivation. The reviewer wants one memorable principle connecting these cases, a derivation of the supervision signal, and enough natural examples to tell practitioners where it matters.

- Audit public training pipelines and carry one convention through retraining, a solver upgrade and end-to-end evaluation.
- Test whether deliberate credit assignment can outperform both preserving and redrawing the displayed order. Compare to strong standalone models, unadapted readers and execution fallbacks.
- Consider a source-label story if it survives counterbalancing. Release a usable audit. Build the talk around a single figure and move ancillary studies to the appendix.

## Agent 2 · Can present-day scores predict future upgrades?

The reviewer highlights [Appendix B](../../paper/v3/tables/absolute.tex). OLMo histories close on average have different returns on the same Python upgrade. Order-specific scores already distinguish them. The proposed next step is to match progressively stronger diagnostics and see whether a meaningful decision still reverses.

- Vary conditional training preferences, tie frequency and single-winner supervision. Cross them with specialist, equal-quality and weaker replacements. Separate changes in available solutions from changes in reader behavior.
- Predict absolute system gains on unseen replacements. Hold out solver families and compare with spending the same budget on direct trials. Evaluate the cost of picking the wrong replacement.
- Test learning from the whole passing set, independent verification, modern generative selection and repeated updates. Establish competence before claiming effects on synthesis or agents.

## What the reviews have in common

Both reviewers want a broader scientific claim with a credible test in a strong system. The [v4 checklist](../../PAPER_V4_PLAN.md) starts with a controlled test of replacement decisions and a public training pipeline in parallel. See the [campaign log](../../CAMPAIGN_V4.md) for results and caveats.

## Submission assessment

The [28 December review of the leading drafts](SUBMISSION_READINESS.md) covers the mechanism and evaluation papers, their nearest alternatives, experiment gaps and release checklist. The older drafts below record how the research question changed.

## Drafts under evaluation

- [Training on Two Right Answers Can Teach a Model When to Copy a Wrong One](../../paper/credit/credit.pdf) asks whether choices on correct training examples change how writers deal with wrong advice on problems they can solve unaided. The [paired-grade demonstration](../../demo/credit/README.md) shows what separate evaluations can establish.
- [Allocation draft](../../paper/v4/allocation.pdf) studies whether the same solver change should occupy a different position for two systems with similar average accuracy. The [audit](../../demo/upgrade/) measures how many calls a decision requires.

These working papers reuse parts of the same study. The choice of a single submission depends on the transfer results and competitive baselines.
