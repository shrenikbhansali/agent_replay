# Replay pairing acts primarily through a display-conditioned prior over tool names

21 December 2026 · [Protocol](912_pre.md) · [Motivation](909_results.md) · [Prior methods](911_literature.md) · [Scorer](../src/separate915.py) · [7B list](../results/program/915/olmo7A/effects.csv) · [1B list](../results/program/915/olmo1A/effects.csv) · [7B order](../results/program/915/olmo7O/effects.csv) · [1B order](../results/program/915/olmo1O/effects.csv)

**Conclusion.** Almost the entire tool-selection dependence induced by replay pairing is a display-conditioned additive prior over tool names, not a loss of ability to distinguish which request belongs to which tool. Across all four panels (7B and 1B; list availability and token-preserving list order), pairwise request discrimination against the 13 unassigned arrival controls is 99.65–99.87% under both familiar and conflicting displays, with assignment-loss differences within 0.002 nats of zero. Matching each display's predicted class marginals with a single additive offset per tool (unique balanced-marginal information projection) eliminates **94%** of the list-availability tool-selection gap and **85–89%** of the order-only gap, raising conflicting-display tool accuracy by 15.44 points at 7B list (75.41% to 90.84%) and 18.59 points at 1B list (66.12% to 84.71%). A small (~1 point, 0.25–2.99 nat) non-additive margin and top-1 residual remains, statistically nonzero in the order-only panels.

## Pairwise request discrimination (invariant to additive tool offsets)

For each of the 36 paired earlier APIs versus the 13 unassigned arrival controls (all $16 \times 16$ request pairs per API pair), $D_{ab}(x,y) = (\ell_{xda}-\ell_{xdb})-(\ell_{yd a}-\ell_{yd b})$ is invariant to any additive shift $q(i,d)+v(c,d)$. Primary contrast is conflict minus familiar pairwise assignment loss in nats (positive favors familiar).

| Panel | Comparison | Familiar loss (nats) | Conflict loss (nats) | Loss contrast (conflict − fam) | Pairwise acc (fam / conf) | Mean margin diff (nats) |
|---|---|---:|---:|---:|---:|---:|
| **7B list (primary)** | **13 arrivals** | 0.006 | 0.005 | **−0.0015 [−0.0037, −0.0002]** | 99.866 / 99.863 (+0.002 pp) | +0.966 [+0.541, +1.405] |
| 7B list | Same-sign earlier | 0.003 | 0.004 | +0.0002 [−0.0006, +0.0012] | 99.896 / 99.858 (+0.037 pp) | +1.906 [+1.514, +2.312] |
| 1B list | 13 arrivals | 0.010 | 0.009 | −0.0011 [−0.0030, +0.0004] | 99.767 / 99.744 (+0.023 pp) | +1.497 [+0.867, +2.140] |
| 1B list | Same-sign earlier | 0.006 | 0.007 | +0.0009 [−0.0006, +0.0023] | 99.809 / 99.733 (+0.076 pp) | +2.988 [+2.402, +3.592] |
| 7B order | 13 arrivals | 0.006 | 0.006 | +0.0003 [−0.0006, +0.0014] | 99.808 / 99.784 (+0.023 pp) | +0.246 [+0.157, +0.343] |
| 7B order | Same-sign earlier | 0.003 | 0.003 | +0.0001 [+0.0000, +0.0003] | 99.883 / 99.873 (+0.009 pp) | +0.500 [+0.423, +0.581] |
| 1B order | 13 arrivals | 0.011 | 0.012 | +0.0001 [−0.0002, +0.0004] | 99.670 / 99.650 (+0.020 pp) | +0.378 [+0.243, +0.522] |
| 1B order | Same-sign earlier | 0.005 | 0.006 | +0.0008 [+0.0003, +0.0012] | 99.799 / 99.764 (+0.035 pp) | +0.790 [+0.627, +0.970] |

The opposite-sign negative check cancelled to $<10^{-10}$ in every panel. All three assignment blocks agree on the primary 7B list loss contrast (−0.0016, −0.0014, −0.0016 nats). While pairwise assignment loss and binary accuracy are essentially saturated near 99.8% under both familiar and conflicting displays, the raw log-odds margin $D_{ab}$ is modestly larger on familiar displays (+0.97 nats out of ~36 nats at 7B list, +0.25 nats out of ~27 nats at 7B order; 18/18 pairs positive on same-sign comparisons across all four panels).

## How much of the top-1 tool-selection gap disappears under additive prior matching?

Constrained 50-way tool selection on the 36 paired earlier APIs (`raw`, `mean` log-centering, `twin` half-difference between complementary fits, and `prior` probability-space balanced-marginal information projection). Note that `prior` uses all 800 unlabeled requests and the known balanced marginal; it is a diagnostic, not an online serving policy.

| Panel | Rule | Familiar (%) | Conflict (%) | Gap (pp) | Won / Lost (conf − fam, pp) | All-50 XY mean (%) | All-50 B (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **7B list** | Greedy (free) | 88.24 | 73.66 | +14.58 [+9.78, +19.43] | — | 82.62 | 88.00 |
| 7B list | Raw constrained | 88.54 | 75.41 | +13.14 [+8.42, +18.03] | — | 83.43 | 88.59 |
| 7B list | Mean-centered | 82.57 | 73.96 | +8.61 [+4.38, +13.21] | 5.47 vs 1.64 / 6.92 vs 7.61 | 77.68 | 83.62 |
| 7B list | Twin offset | 85.29 | 78.05 | +7.23 [+3.78, +11.18] | — | 83.06 | 88.59 |
| **7B list** | **Prior-matched** | **91.65** | **90.84** | **+0.81 [−0.16, +2.24]** | **16.71 vs 5.54 won / 1.27 vs 2.43 lost** | **90.35** | **91.75** |
| **1B list** | Raw constrained | 83.61 | 66.12 | +17.49 [+12.46, +22.77] | — | 77.43 | 80.56 |
| 1B list | Mean-centered | 69.39 | 59.29 | +10.10 [+5.73, +15.16] | — | 65.73 | 71.69 |
| **1B list** | **Prior-matched** | **85.79** | **84.71** | **+1.09 [−0.97, +3.28]** | **20.82 vs 6.97 won / 2.23 vs 4.79 lost** | **85.49** | **87.28** |
| **7B order** | Raw constrained | 88.08 | 80.95 | +7.13 [+3.34, +11.18] | — | 85.27 | 86.16 |
| **7B order** | **Prior-matched** | **90.99** | **89.93** | **+1.06 [+0.42, +1.77]** | **9.95 vs 5.53 won / 0.97 vs 2.62 lost** | **89.22** | **89.91** |
| **1B order** | Raw constrained | 82.87 | 72.38 | +10.49 [+6.25, +15.13] | — | 79.05 | 82.00 |
| **1B order** | **Prior-matched** | **86.66** | **85.48** | **+1.19 [+0.42, +2.01]** | — | **85.42** | **86.56** |

**Why mean-centering failed while prior-matching succeeded.** Subtracting per-class mean log-probabilities (`mean`, and the earlier negative result in [731](731_results.md)) degrades all-50 accuracy from 83.43% to 77.68% at 7B list (and 77.43% to 65.73% at 1B list) because average log-scores are dominated by far-negative non-target entries (down to −78 nats). Probability-space marginal matching weights each class strictly by predicted probability mass near the decision boundary, lifting unaided (`D`) 7B tool accuracy on specialized models from 79.00% to **91.94%** (and on balanced `B` from 89.88% to **93.62%**, exceeding `B`'s fully assisted accuracy of 89.00%).

## Variance decomposition of log-score differences between opposite fits

Mean over the three complementary assignment pairs (`X1−Y1`, `X2−Y2`, `X3−Y3`), across all 800 prompts, 4 displays and 50 classes (`energy.csv`, `view=all`). `Interaction` subtracts each `(prompt, class)` mean over the four displays first.

| Panel | Total $\mathbb{E}[\Delta^2]$ | Total row+col share | Total col after row | Interaction $\mathbb{E}[\Delta_{\text{int}}^2]$ | Interaction row+col share | Interaction col after row |
|---|---:|---:|---:|---:|---:|---:|
| 7B list | 27.124 | 88.1% | 86.8% | 14.867 | **87.1%** | **86.0%** |
| 1B list | 44.324 | 89.2% | 88.2% | 25.684 | **88.5%** | **87.1%** |
| 7B order | 3.905 | 62.2% | 44.5% | 1.679 | **55.1%** | **41.5%** |
| 1B order | — | 58.4% | 47.9% | — | **58.8%** | **50.4%** |

## Verification and numerical audit

The initial untested version of [separate915.py](../logs/separate915.7861813.py) used first-order iterative scaling (20,000 Sinkhorn steps), which stalled above the required $10^{-7}$ marginal residual on sharp LLM log-probabilities (jobs 7861813, 7861814, 7861815 stopped at the residual assertion without writing outputs). We archived that version and replaced `fit_prior` with a damped Newton solver on the strictly convex dual objective $F(u)=\sum_i \log\sum_j \exp(x_{ij}+u_j) - (n/c)\sum_j u_j$ subject to $\sum_j u_j=0$, which solves the same unique information projection. Planted job [7861982](../logs/ed-toy915b-7861982.log) verified exact agreement with Sinkhorn ($<10^{-10}$ in probability, $<10^{-9}$ in $u$), sharp-scale stability ($15\times$ logits), offset invariance and planted contrasts. Certified panels: [7861983](../results/program/915/olmo7A/checked.json) (max residual $4.15\times 10^{-10}$), [7861984](../results/program/915/olmo1A/checked.json) ($8.95\times 10^{-12}$), [7861985](../results/program/915/olmo7O/checked.json) ($7.65\times 10^{-8}$), and [7861986](../results/program/915/olmo1O/checked.json) ($1.41\times 10^{-9}$).

## Scope and next questions

These scores evaluate **constrained tool-name selection only**, not full argument generation, and `prior` assumes access to the balanced 800-request query stream. Two immediate questions follow: (1) if we select the tool name with prior-matched scores and condition the frozen model on that tool-name prefix to generate arguments freely, does the full-call gap (26.91 points unaided in [835](835_results.md)) also collapse—proving argument competence was intact—and (2) can an **online** estimator (using only archived training requests or a streaming unlabeled query window, with no batch oracle or balanced-traffic assumption) recover most of the gain?
