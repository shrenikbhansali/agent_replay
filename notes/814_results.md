# Can an agent rehearse for the memory it will have?

21 December 2026, 01:35 UTC · [Plan](811_pre.md) · [Setup](817_checks.md) · [Scoring](../src/index814.py) · [7B](../results/program/814/olmo7/effects.csv) · [1B](../results/program/814/olmo1/effects.csv)

**Yes, but the gain is asymmetric.** At 7B, planning for the actual memory rather than its complement improves exact calls by 6.31 points [3.12, 9.62]. Most of the change comes from better unaided practice on the skills that lose their demonstrations. Rehearsing consistently with help is detrimental even for the skills that keep their records under this routing rule. A simpler learner that can handle both views remains competitive. Direct-only learning wins at the final checkpoint.

## What the agent knows

At each update all systems have the same demonstrations available in the training archive. We change only how the paired tools use demonstrations during replay. The final deployment bank contains the two archive records for each of 32 tools. It omits all records of the other 18. Every action remains callable. On any of the 800 held-out training-source STE requests a harness can read the top two retained records with E5 and compare top similarity to a threshold. This threshold is learned separately for each bank on the 100 known archive requests, leaving out a query's own record if present. It is shared across all weight histories for the given bank. No true skill is supplied. This tests genuine memory restriction without a label-based router.

The six equal-size plans form three complementary pairs. Each agent rehearses one member of every earlier pair with examples and the other without them. For an aligned policy the live bank retains the supported member. For a reversed policy the same bank is served to a model trained with the opposite assignments. The training retriever in these histories is lexical. The main evaluation uses E5. For a direct-only policy changing the bank cannot affect answers. Its estimated alignment effect is exactly zero.

| Complete STE call, mean across the six planned banks | 7B | 1B |
|---|---:|---:|
| Aligned, similarity gate | 54.25 | 45.83 |
| Reversed, same gate | 47.94 | 41.21 |
| Aligned, always show examples | 52.54 | 43.94 |
| Reversed, always show examples | 47.69 | 40.38 |
| Mixed lexical, same E5 gate | 55.44 | 48.40 |
| Mixed E5, same gate | 53.81 | 49.00 |
| Always practice and serve with E5 | 40.60 | 39.02 |
| Always use names and E5 | 47.06 | 41.38 |
| Always practice and act unaided | **60.00** | **50.50** |

The three 7B gated effects are +7.25, +6.00 and +5.69 points. At 1B they are +4.25, +4.81 and +4.81, averaging +4.625 [0.73, 8.25]. At 7B, changing the serving retriever to the same lexical one used in training gives +6.37 [3.44, 9.58]. When we always show E5 examples the alignment effect is +4.85 [1.46, 8.38]. The main 7B policy trails direct-only learning by 5.75 points [2.75, 8.77] and mixed lexical training under that gate by 1.19 [−0.63, 3.27]. Against mixed E5 training it gives +0.44 [−1.69, 2.58]. Earlier favorable results for a specialist in [809](809_results.md) concern a complete index and allow reads for both pre-update and post-update requests. This table concerns a smaller index and only the final post-update checkpoint.

## Where the difference comes from

| True target group, scored after deployment | 7B aligned | 7B reversed | Difference, points | 1B difference |
|---|---:|---:|---:|---:|
| Paired, both demonstrations retained | 52.89 | 57.52 | −4.63 [−7.64, −2.03] | −7.00 |
| Paired, neither retained | 45.66 | 23.44 | +22.22 [12.96, 31.83] | +19.56 |
| Last 13 APIs | 64.50 | 64.58 | −0.08 [−0.24, 0.00] | +0.40 |
| New nonempty calls, 158 requests | 30.49 | 25.32 | +5.17 [2.05, 8.14] | +4.11 |

Within the 36 paired APIs each request has three exposures with its demonstrations retained and three without. The alignment advantage is +8.80 points [4.37, 13.40] on the 576 paired requests. Across 4,800 request and bank pairs, [the E5 rule](../results/program/814/olmo7/routing.csv) supplies examples on 2,650. Of these, 2,236 contain the right tool. The two retrieved candidates would have included it on 2,788 pairs. An index that contains a skill's records can still return irrelevant demonstrations, or supply no help after the gate. The disjoint experimental units have not increased sixfold.

Uncertainty uses 10,000 shared resamples of the 18 paired APIs as pairs within the three original introduction cohorts and the 13 most recent APIs separately. We leave one unpaired earlier API fixed. The intervals condition on the fitted agents, six assignments, one release order and existing questions. They do not quantify generalization to a different memory budget. The follow-up [817](817_pre.md) varies membership of each pair over all settings of the other seventeen and tests whether a memory can be chosen on prior training examples.

