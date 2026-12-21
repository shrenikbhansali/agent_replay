# How much does the displayed inventory give away?

20 December 2026 · [Definition and derivation](732_pre.md) · [Computation](../src/information732.py) · [All estimates](../results/program/732/summary.csv)

The training histories let us ask what a learner could infer if we deleted every request and kept just the displayed list. A lookup table predicts the most common target action for each distinct inventory in the history, using the same observations to fit and score it. This is an in-sample property. It cannot measure generalization or tell us which features a neural model actually uses.

| History | Orders | Information supplied by the old list within an update, bits | Accuracy with the old list alone | Accuracy with the current list alone |
|---|---:|---:|---:|---:|
| [ALFWorld](674_results.md) | 3 | 1.535 | 100.00% | 54.55% |
| [Schema-Guided Dialogue](693_results.md) | 5 | 1.654 | 57.98% | 31.49% |
| [STE](712_results.md) | 1 | 0.639 | 8.93% | 6.97% |

Each entry gives the arithmetic mean over curriculum orders. The unit within each order is one training presentation, including repetitions. The tool is a behavior in ALFWorld and a method name in the other two tasks. The accuracy columns ignore the update. The information column conditions on it. All examples in one update share a list after refreshing it, so the corresponding conditional information is exactly zero. A current menu can still predict a skill across updates. For example, in STE the pooled mutual information after refresh is 1.381 bits.

With one behavior per release, the historical list perfectly identifies the correct ALFWorld procedure throughout training. Its strongest form is a useful experimental setup and a serious limitation on realism. Several APIs per release and repeated names in dialogue make inferring the exact operation from the menu much harder. A single scalar cannot explain the behavior change across tasks. Among other differences, an ALFWorld behavior is only part of an executable solution.

## Can we vary this quantity while holding the batch contents fixed?

In [the STE paired assignment design](727_pre.md), all assignments have the same number of full and blank displays in each optimizer batch. The conditional information about the action in the **rehearsal** stream is 0.9803 bits with one display per paired skill (each X and Y), 0.0018 with one display per archived example (I), 0.0295 with independent draws per pair (R) and zero when each example alternates (B). The lone unpaired earlier method and partial exposure cycles explain the small departures from ideal values. With incoming examples included, all X and Y give 0.4233 bits.

These values lead to a sharper check on interpretation. Swapping X and Y preserves the information and the display frequencies, but changes which individual operations are cued by each display. Assess those operations on the very same prompts under both learned systems. A change in the resulting interaction can tie behavior to what the list predicts in rehearsal. It cannot by itself justify assigning tools this way at deployment. This audit was done after the initial performance findings. No decision threshold or gate was selected from the audit.
