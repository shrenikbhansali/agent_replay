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

### Feasibility of a later-token intervention

The [support audit](prefix-support.json) applies the [earlier display change](../public_order/inventory.json) to these 244 lists. The chosen solution and at least one still-competing solution with a different next token must both move. The immediately preceding token is an eligible control if it retained exactly the same set of successful candidates. Moving is necessary for this check, but does not guarantee that the model noticed, that the two positions have equal loss, or that the difference is large enough to measure.

Of 315 later splits, 216 meet the movement check and 286 have the preceding control. **196 meet both, on 148 lists.** The median first split occurs at zero-based token 3 and the median later split at token 20. Only **67 lists** have both movement and a preceding control at every split including the first. The count of usable lists matters more than the number of loss terms. This bank is useful for testing implementation. It provides little justification for a large confirmatory training campaign.

## Can we predict which position survives verification?

[Protocol committed before scoring](https://github.com/shrenikbhansali/agent_replay/blob/46fdd6dc/prereg/v4_pairing_probe.md) · [Results including class counts and controls](results.json)

Use the original 512 questions for discovery and 1,024 different groups for evaluation. Each question comes from a retained two-solution GenSelect record with one matching boxed number. The released teacher chose it. The archive is already selected on that fact. For each project collector, randomly order the pair once and keep it if the proposed selection passes. The second ordinary order is for auditing. Features see the problem and candidates as an unordered set. The target collector's evaluation decisions, answer key and published choice are unavailable to the predictor.

**Result.** Qwen3-14B and OLMo 3 7B cleared the initial accepted-position criterion. Neither cleared the second criterion. The length and formatting baseline captured nearly all the predictive performance on the switch task. The original GenSelect positions did not clear the first criterion. We will stop the proposed text predictor here. A simpler feature could still be a genuine cause of selection or learning. This study identifies neither causal effect.

| Collector | Accepted in sampled order | Text AUC [90% interval] | Format AUC | 95th percentile of shuffled AUC | First criterion |
|---|---:|---:|---:|---:|---|
| Qwen3-14B | 615 | .560 [.520, .599] | .576 | .539 | Pass |
| OLMo 3 7B | 591 | .554 [.513, .594] | .595 | .539 | Pass |
| OLMo 3.1 32B, diagnostic | 590 | .547 [.500, .591] | .547 | .542 | Stop |
| Historical release | 1,024 by inclusion | .523 [.493, .553] | .513 | .529 | Stop |

Text adds hashed lexical unigrams and bigrams to length, line, word, number, symbol, math markup and case counts. Format uses the counts alone. An AUC of .5 is chance. The criterion requires a point estimate of at least .55 with its lower bound above .5 and an estimate above the 95th percentile of 1,000 independently refitted count-preserving permutations. A higher AUC indicates greater predictability of the retained position. It does not imply higher task accuracy.

**On which side does a switch land?** Among questions where reversing the order changes the chosen identity, the teacher must have chosen the same physical slot twice. Predict that slot. Balanced accuracy gives each direction equal weight so that a constant preference earns 50%. Both classes meet the required support counts in all three models.

| Collector | First / last switches | Text balanced accuracy | Format | Difference in pp [90% interval] | Two extra calls to another model |
|---|---:|---:|---:|---:|---:|
| Qwen3-14B | 111 / 397 | 66.41% | 66.77% | −0.36 [−3.30, +2.50] | 69.20% |
| OLMo 3 7B | 351 / 184 | 71.15% | 70.60% | +0.54 [−1.27, +2.36] | 72.27% |
| OLMo 3.1 32B | 554 / 42 | 62.22% | 60.90% | +1.32 [−2.70, +5.23] | 62.45% |

All three exceed 60%, yet none achieves a three-point advantage with a positive lower bound. The co-primary upper bounds fall below three points conditional on the discovery fits. The 32B comparison is less precise. The last column adds a separate reader's scores in both orders to the format features. Its additional cost and access to another reader distinguish it from a text-only predictor. Intervals resample the evaluation questions within class 5,000 times, conditional on the discovery sample and realized acquisition. No training, familywise test, future-model prediction or out-of-domain replication is implied.

### How much can the acceptance test tell us?

[Accounting check](ceilings.json) · [Derivation](../../../prereg/v4_probe_ceiling.md)

The acceptance test can reward a predictor that recognizes instability alone. For example, OLMo 3.1 32B nearly always takes the first position on switchers. Even just knowing whether acceptance forces one position, without knowing which, would permit an AUC of .762 under fresh fair acquisition on this finite population. Knowledge of exactly which orders succeed would give .844. Neither is an attainable baseline without auditing the teacher. These values average over possible new display coins. A realized sample can differ.

| Collector | Both pass | First only | Last only | Neither | Expected accepts | AUC with forced status alone | AUC with both outcomes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-14B | 376 | 111 | 398 | 139 | 630.5 | .643 | .812 |
| OLMo 3 7B | 319 | 351 | 184 | 170 | 586.5 | .579 | .849 |
| OLMo 3.1 32B | 304 | 554 | 42 | 124 | 602.0 | .762 | .844 |

Two Qwen calls had tied scores and abstained. A record can pass one way and abstain the other, so its acceptance can be forced without two different answer choices. This gives Qwen 398 last-only acceptances but 397 last-slot switches. Neither OLMo model tied. The historical release lacks the counterfactual teacher decisions required for this calculation.

## Reproduction and limits

See the [campaign record](../../../CAMPAIGN_V4.md) and [next study](../../../notes/V4_CREDIT_NEXT.md). ICE used the current pinned research runtime and 15 H100 jobs plus one H200 job. All 16 completed in 4,439 allocated GPU-seconds (1.23 GPU-hours). The original D0 scores, private registry, published source shards, prior model manifests and archived training lists are required for the full run. The public files contain aggregate checks and digests only.

1. Check the eight synthetic tests with `PYTHONPATH=src python3 tests/smoke_v4_probe.py`. Use the Slurm launcher for the remaining commands. An existing receipt includes the original job ID. Keep the original run directory intact and use a clean output workspace for a rerun.
2. Run `python3 -m v4.probe_panel` on six CPUs. Confirm the [export](../../../src/v4/probe_panel.py) reproduces the old keys, panel and screen counts. Exclude the first 1,536 groups in the specified order from any future native or confirmation population. Their joint digest is in `results.json`.
3. Run `python3 -m v4.probe_worker KEY PART` once per model (q314, o37, qwen3, o332) and part (0–3). The [worker](../../../src/v4/probe_worker.py) reads questions and solution strings only. The [analysis](../../../src/v4/probe_report.py) verifies both panels and joins the keys. Run `python3 -m v4.probe_report` on CPU, followed by `python3 -m v4.probe_ceiling`. The [statistical code](../../../src/v4/probe_stats.py) and tests document the frozen features and bootstrap. As in D0, device differences may affect BF16 scores near zero.
4. For the archived training exposure, run `python3 -m v4.logged_prefix` then `python3 -m v4.prefix_support` on CPU. These use the previous training archive and tokenizer files, with no test outcomes. The samples in the two analyses need not be mutually disjoint. Keep their interpretations separate.
