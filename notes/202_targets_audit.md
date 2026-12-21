# How target stability changes what gets recovered before any new update

16 December. [Design](202_targets_pre.md). CPU 7787906 checked all six prompt layouts at both tokenizers, every blocked or dominant offer against an independent public rule and both true histories, and 36 marginal gradients against direct enumeration or the original Count loss at the same parameters. [Input hash](../results/cl/travel_feed/targets/inputs.csv) b5378b568bc87d4da35dd8aab833298e0bbddca06aaf1520965e92854c414393. CPU 7787927 generated and froze all 72 arrays before opening the evaluation labels. [Provenance](../results/cl/travel_feed/targets/targets.csv) 7701cbe231345b35a27917e38c42f6f6cf39b384b9e6fcd192cf025851e58f54. Additional display-wide offsets leave the assignments unchanged on every input.

[Diagnostic table](../results/cl/target_start/mean.csv). Soft targets are converted to a binary guess by marginal probability >0.5. The joint MAP and thresholded marginal do not have to agree. For hard targets the reported mass is one on the choice, regardless of how uncertain the estimate is.

|Model|Choice construction|Correct|Mean mass on truth|Mean top mass|Disagree across displays|
|---|---|---:|---:|---:|---:|
|1B|Local hard|54.33|54.33|100|49.02|
|1B|Frozen soft|54.38|50.42|53.04|49.05|
|1B|Fixed|77.08|77.08|100|0|
|1B|Pooled soft|77.08|50.41|50.61|0|
|1B|Centered|77.08|77.08|100|0|
|7B|Local hard|59.86|59.86|100|44.97|
|7B|Frozen soft|60.39|52.19|55.09|42.87|
|7B|Fixed|81.25|81.25|100|0|
|7B|Pooled soft|78.12|52.36|52.96|0|
|7B|Centered|78.12|78.12|100|0|

All numbers percent. Disagreement compares two different menu displays for the same customer, service and history. The 7B pooled hard estimates are 21.39 points more accurate than the local hard estimates. Taking a simple majority over the local hard estimates also gets 77.08% (ties on 2.08% broken toward price). The soft estimates can be nearly uniform despite their useful ordering. This measures targets before any optimization and is compatible with poor results from training on them.
