# Switching only the requested edition changes the fate of a new record

15 December 21:12 UTC. [Per-run contrasts](../results/cl/edition_olmo1/difference.csv), [means](../results/cl/edition_olmo1/difference_means.csv), [alternative readers](../results/cl/edition_olmo1/reader_means.csv), [raw generations](../results/cl/edition_olmo1/raw.csv). Three seeds, 82 historical posts reused across seeds and questions. The 1B OLMo 2 reader is unchanged within each row. On a live change the edition field alone varies, all four new names and their assignments stay fixed, and the answer should stay the same. On ordinary and historical questions the answer should differ across editions. Pre is the original checkpoint. Other rows are after the third edition.

| History | D1 | D3 | Edited1 | Edited3 | Difference in edited | Alternate difference |
|---|---:|---:|---:|---:|---:|---:|
| Pre |97.2|0.0|54.9|59.8|−4.9|−3.7|
| Blank |97.2|100.0|49.2|67.1|−17.9|−18.7|
| Unrelated |98.4|100.0|37.8|0.4|+37.4|+36.2|
| No rehearsal |0.0|100.0|0.0|0.0|0.0|0.0|
| Practice |98.0|99.2|74.8|82.5|−7.7|−9.8|
| Rollback |97.6|99.6|51.2|44.7|+6.5|−0.8|
| Shuffled |97.6|100.0|65.0|63.0|+2.0|−8.9|

The Unrelated primary mean misses +40 with +37.4 [18.3,52.4], and +37.0 switch from a correct first-header response to the third-header fallback, below the predicted 50%. D difference −1.6 passes. Restricting to the 79.7 of 82 posts on average passing both no-report and both archive answers changes the contrast to +37.5 [18.3,52.6]. Blank and Practice differ from Unrelated by 55.3 and 45.1 points in the predicted signed direction. The absolute contrast decreases by 19.5 and 29.7, respectively. Even on the initial model the contrast differs from the endpoint. Earlier teaching and date identity are confounded within a row. Only across rows do we compare histories at fixed date. A willingness to answer for an old edition also requires content-specific success, so the 37.8% is far below the 89.8% observed when the old edition was given its original familiar names. The interval is a split range. This is not an estimate of the fraction of general language model problems affected.

For the third edition, direct J is zero. Forcing a blank answer on archive requests gives 0.4. Unconditionally using the first header on live queries gives 0.0, since irrelevant sheets cause the old default to be returned. Retain the proposed answer only if the earlier answer changed from blank and the answer is on the sheet. This raises J to 35.4, up 35 points from forced archive and R down 2.1. A change alone gives 32.1. With the same procedure and header 2 or 3 the score is 0.4. **The simpler predicted-post resolver wins at 100%**. This is diagnostic evidence only.

CPU 7776212 validated the exact input equality and supplementary list alignment, 7776246 one-run verification, 7776308 independent re-score of 60,270 strings. 11 H100 and 10 H200 jobs, 777 GPU-seconds. No truncations. The recomputed v34 generations differ from 142 on nine strings among 14,760. Largest single-run discrepancy 2/820, zero in the main Unrelated comparison. The 1/82 (1.22%) discrepancy for a nonprimary generated post in the pre-training control, seed 23, exceeds one percent for that individual set of keys. That repetition is included. Bit-exact equality after greedy decoding on a different device is not assumed. Larger replication scores to follow with the 147 checkpoints.
