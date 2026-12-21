# Did the agent collect better examples?

17 December, 05:54 UTC. [Design](317_archive_pre.md) · [Cross-size comparison](317_transfer_pre.md) · [Exact branch protocol](317_branch.md) · [Original online result](307_results.md).

In the original experiment, changing the external fit between rounds increased the skill of the 1B model in isolation by about three points and decreased that of the 7B model by two to three points. The later examples changed. So did the relationship between the random draws and the identities of examples that were present in both training sets. We asked whether a fresh model would also benefit from those histories if it drew the same examples whenever possible.

### Same size

CPU analysis 7802530 verified the first 36 pairs. At each size and within each domain, cross three collection seeds and three recipient seeds. Every pair starts from the same saved prefix of weights, optimizer and random state. Reuse the same training request in both archives as often as a coupling with uniform marginals permits. Of 1,536 sampled comparisons, 95.85% on multimedia and 91.39% on Hugging Face coincide on average. Each recipient gets the archived feedback only. Test the model in isolation, with the common planning solver and reference tool count. These are paired differences in exact plan accuracy in percentage points. Intervals resample tool sets conditional on the observed 3 by 3 runs. The last column gives the range of the nine seed combinations.

|Collector and recipient|Domain|Online UP−UL|New recipients UP−UL|Range|
|---|---|---:|---:|---:|
|1B|[Multimedia](../results/skills/graphs/replay317_m_307_317_327_r731_732_733_same_summary.csv)|+3.16|+.03 [−.92,.95]|−1.62 to +2.54|
|7B|Multimedia|−2.46|−.13 [−.90,.62]|−2.31 to +1.15|
|1B|[Hugging Face](../results/skills/graphs/replay317_h_307_317_327_r731_732_733_same_summary.csv)|+3.28|+.11 [−.58,.80]|−.98 to +1.41|
|7B|Hugging Face|−2.72|+.22 [−.42,.84]|−1.97 to +1.97|

The collection differences fail to reproduce the size-specific pattern. There is little evidence that the larger set of successes is a better or worse dataset for a fresh model under this rehearsal schedule. Coupling reduces variation within paired differences and leaves the intended marginal practice distribution intact. This experiment changes the recipient seed, training history and numerical execution, and severs the feedback loop. It does not prove that one particular random draw caused the original results. The evidence for the value of changing the external objective on the **complete** agent is a separate question.


### Changing the recipient size

Analysis 7802926 verified all 72 pairs. Use the same statistic and pairing as above. A 1B collector sending experience to a fresh 7B model changes success by +.54 [−.28,+1.35] on [multimedia](../results/skills/graphs/replay317_m_307_317_327_r731_732_733_full_summary.csv) and −.61 [−1.25,+.02] on [Hugging Face](../results/skills/graphs/replay317_h_307_317_327_r731_732_733_full_summary.csv). In the reverse direction the differences are −1.00 [−1.71,−.26] and +.23 [−.37,+.85]. Differences averaged over the four size pairs are −.14 [−.59,+.32] and −.01 [−.35,+.31]. The four-cell interactions are +.36 [−1.10,+1.80] and +.70 [−.49,+1.91]. Only one of the eight cellwise contrasts excludes zero without adjustment. Its nine seed-pair means range from −2.54 to +.69. We saw no general transfer advantage of the changed experience stream. The system-level gain from the different external objective remains the stronger empirical result.

