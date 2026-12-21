# Later clients can preserve or disrupt preferences for earlier clients

See [prediction](181_clients_pre.md), [audit](181_clients_audit.md), [1B](../results/cl/clients_olmo1/full_mean.csv) and [7B](../results/cl/clients_olmo7/full_mean.csv). CPU 7781063 verified histories. Pilot 7781301 failed on a reused variable name, fixed in 7781371. Checks 7781621 and 7781935 cover 36 and 18 fitted models including reused initial and stable fits. Success means an exact generated name with rank badges derived from inventory. Rates include invalid responses. Orders requires both menu positions correct. Histories requires two independently trained agents with opposite preferences to both answer correctly on the same prompt. Identify uses centered name scores on 16 calibration pairs. Raw removes the badges.

|Model|Training|Per order|Orders|Histories|Lost|Gained|Valid|Identify|Raw per order|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1B|alone|65.36|56.84|42.81|12.48|26.37|99.56|76.04|49.80|
|1B|batch|50.36|37.14|13.28|17.01|15.89|99.66|70.83|50.13|
|1B|pass|48.71|37.11|14.68|18.83|16.06|99.87|65.62|50.00|
|1B|rapid|50.36|36.04|12.66|17.04|15.92|99.76|66.67|49.48|
|1B|rename|68.13|61.43|46.84|13.35|30.00|99.37|71.88|51.89|
|1B|warm|51.48|35.48|23.80|0.00|0.00|99.56|78.12|50.13|
|7B|alone|74.17|72.04|60.12|12.00|14.29|99.58|72.92|61.78|
|7B|batch|51.86|36.46|13.96|28.91|8.89|99.67|71.88|51.89|
|7B|warm|71.88|62.21|52.41|0.00|0.00|99.30|80.21|53.91|

Alone (stable identities) minus Batch improves per-order accuracy by 15.01 points at 1B [9.52, 23.63] and 22.31 at 7B [15.48, 33.89] across paired split means. The gain over the initial model is 13.88 at 1B and 2.29 [−0.98, 4.49] at 7B. At 7B this mainly protects skills. A stable rename preserves the benefit. By-pass and rapid identity changes erase it. This supports the 1B gains forecast. Identification deteriorates even for Alone. Better use of remembered choices is plausible.

All percentages concern earlier clients. The intervention concerns new clients only. Batch changes the learnability of later users. No mechanism uniquely identified. Only three partitions. [Stored-priority comparison](173_results.md) remains important.
