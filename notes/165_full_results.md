# Do all uninformative histories have the same effect?

16 December. [Design](165_alias_pre.md) and [initial recovery and identification experiment](165_initial_results.md). CPU 7778719 reverified all 60 checkpoints, 30,720 request evaluations and 2,580,480 action decisions, including the 24 in the first report. [Full table](../results/cl/alias_olmo1/rates_B.csv), [per split](../results/cl/alias_olmo1/splits_B.csv), [oracle limits](../results/cl/alias_olmo1/signature_means.csv). Each B row pools the same 256 requests per split for each of four agents, equal weights on the three splits. All numbers in percent. See the first report for split variation in the strongest effect.

| Continuation | Ordinary | Review | Unrelated | All 3 fallback | Constant new default | All 81 | Three scores | Four separate | Hard oracle 81 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial |97.43|96.88|89.81|88.35|0.16|75.94|90.07|90.40|99.4|
| Blank |97.33|93.39|55.47|52.67|7.39|54.43|86.49|87.37|99.2|
| Unrelated |97.75|97.59|97.75|97.01|85.16|1.40|61.56|64.00|38.6|
| Consensus |97.56|76.69|48.57|37.76|1.01|61.72|86.78|86.98|99.3|
| Vary together |97.33|97.40|42.12|41.24|0.00|73.08|87.83|87.79|98.9|

Initial uses the prior ordinary destination. Constant means outputting the correct ordinary response for all 81 live assignments. The last three columns test which task entry governs a live action. Hard oracle is the best possible identification with all 81 decisions on the same request and order. The oracle can use the answers to the evaluation to break ties optimally in expectation. The other two decoders receive current action scores alone. A selected entry automatically specifies all 81 actions.

Blank, Unrelated and Consensus have precisely the same ordered targets and questions. Rehearsal on A is common. None of the four updates reveals the old private convention. **The harm is conditional.** Learning to ignore irrelevant entries is useful. The agent now rejects such entries correctly on 97.75% of requests but also ignores the agent's own entries. The other policies transfer some responsibility back to the listed entries at a large cost in rejection. Anyone comparing raw joint success should count that cost. A host aware of which service applies can use the new ordinary answer whenever the board is irrelevant or under review. This is an explicit structural assumption, including when it helps recovery. A score advantage over the hard oracle here is specific to Unrelated. It must be measured again for richer hard interactions.
