# Decision memo: Is the proposed discovery spotlight-worthy?

**B — Yes. I would proactively advocate a spotlight for the full proposed success, at roughly the stated effect sizes, without requiring C.** I mean a paper worth featuring to a broad NLP audience for its scientific contribution, independently of conference presentation or award decisions.

### Why B crosses that threshold

The discovery I would feature is this: **learning from verified correct answers can make a model worse than it was before training at recognizing correctness, even when the shortcut it learned is no longer available.**

The earlier manuscript establishes a striking phenomenon: credit at a single branching token can determine which wrong answer a model subsequently copies. But a reader can reasonably interpret that as learning a particularly powerful selection policy. The proposed paper would change that interpretation substantially. The student now performs worse when evaluating solutions individually, without a competing proposal, position cue or index. Balanced training preserves performance. The distinction between *acquiring a bad preference* and *degrading an existing evaluative behavior* is scientifically important.

Neither positional shortcuts nor the benefits of shuffling are sufficiently novel by themselves. What elevates this result is the conjunction of three discoveries:

- **Verified selection can manufacture misleading supervision.** Fair presentation before filtering need not produce fair presentation among accepted demonstrations.
- **The resulting harm outlasts the opportunity to exploit the cue.** The comparison against the unadapted student distinguishes deterioration from merely foregoing improvement.
- **The effect reaches consequential exposure levels.** An independently traced public training distribution supplies enough skew, on its supported two-candidate subset, to produce both recognition and task-level losses in the experimental writers.

At the proposed thresholds, a 2.5-point recognition loss and a 0.5-point incoming accuracy loss are modest, not spectacular. But the latter represents five additional failures per thousand incoming tasks relative to balanced training, not merely a difference on selected conflicts. I find that consequential precisely because the verified targets are unchanged and the intervention is so limited.

The broader lesson is that researchers should evaluate what filtering teaches **beyond the correctness of the retained targets**. That has implications for synthetic data, distillation and training models to evaluate proposed solutions.

B would not establish erased knowledge, prove that recognition loss mediates writing errors, or demonstrate damage to a particular released model. Those limitations constrain the headline, but do not defeat the discovery.

### A — No, narrowly

This would be a strong scientific paper, considerably beyond an artificial shortcut demonstration. Replication under logged collection conditions in math and code, across students and collectors, matters enormously. Nevertheless, at these effect sizes, I would still want evidence that the consequential exposure exists outside the researchers’ collection recipe before advocating exceptional broad attention.

**My boundary for B:** If the public-rate experiment established recognition deterioration but left downstream accuracy effects unresolved, I would withdraw my spotlight advocacy. Having both independently confirmed at externally grounded exposure is what tips my decision. This is a substantive boundary, not a distinction between 2.49 and 2.50 points.

### C — Yes, emphatically

C would establish that the discovery survives the actual training and deployment conventions of an external pipeline and generalizes beyond the original adaptation setting. It would materially strengthen the practical implications. I would pursue it, but I would not hold B hostage to it.

### Sufficiency versus likelihood

My yes on B is conditional only on the stipulated success. The existing retained sample—535 first positions among 1,054 single-success pairs—provides little reason by itself to expect effects of the proposed magnitude. Conditional exposure may tell a different story, but that remains unmeasured. **B is scientifically sufficient in my judgment; whether nature will supply B is a genuinely open question.**
