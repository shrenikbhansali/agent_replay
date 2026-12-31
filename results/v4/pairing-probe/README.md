# Acceptance and training choices on GenSelect

31 December 2026 UTC · [What the reviews asked](../../../reviews/v4/hidden/README.md) · [Prediction plan](../../../prereg/v4_pairing_probe.md) · [Interpretation of the AUC](../../../prereg/v4_probe_ceiling.md) · [Logged prefix analysis](../../../prereg/v4_logged_prefix.md)

These are two development analyses. They answer different questions on different samples. No student was trained and neither sample can supply independent confirmation.

## Where the teacher's recorded choice becomes visible

In the [original 2,048-list training sample](../wild/sample.json), 1,295 lists had one passing solution and 753 had several. We followed the recorded target token by token, retaining every passing solution still consistent with its prefix. On **244 of the 753 ties (32.4%)**, the first token that eliminated a passing alternative left at least two passing solutions in play. It took up to five such decisions to identify the chosen reply.

| Decisions that narrow the passing set | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Training lists | 1,295 | 509 | 180 | 58 | 5 | 1 |

Score the first displayed position +1 and the last −1, interpolating for positions in between. With all successes still possible, take their mean score. At each narrowing step, measure how much that mean changes. These differences telescope to the score of the recorded solution. Compute the sums within each list, then average lists equally.

| Component | All lists | Ties only |
|---|---:|---:|
| Mean under uniform choice among successes | +0.04300 | +0.05682 |
| Change at first split | +0.05245 | +0.14265 |
| Sum of later changes | +0.03173 | +0.08630 |
| Remaining ambiguity at end of reply | 0 | 0 |
| **Recorded mean** | **+0.12718** | **+0.28577** |

The first split accounts for **62.3%** of the mean shift above uniform choice. The 315 additional decisions account for **37.7%**. Both tokenizers give the same aggregate counts and scores. The 1,068 distinguishing positions among successes occupy 0.063% of 1,700,040 OLMo targets and 0.060% of 1,777,462 Qwen targets. We reproduced the archived first-split and final ranks among passing solutions and the target counts for each tokenizer. They use the same lists.

This is an accounting identity for displayed positions. It does not estimate causal contributions to a student's errors. A teacher might prefer better reasoning. The signal at a later position can also depend on reaching the teacher's earlier prefix. [Archived one-label experiments](../../../paper/extensions/training/lists.tex) found a small, inconsistent effect on the order gap. They did not isolate the later decisions. The [whole-derivation comparison](../../../prereg/v4_wild_factorial.md) also changes material outside those decisions. [Aggregate results](logged-prefix.json) · [Audit code](../../../src/v4/logged_prefix.py).
