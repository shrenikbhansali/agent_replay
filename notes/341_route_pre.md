# Who must learn from the failed plan?

December 17, 07:28 UTC. [Crossed replay](337_results.md) and [matched examples](338_results.md) are known. The earlier experiment crossed the final states. Here we will intervene where the information enters.

Take one of the two fixed 336 logs, P or B. Fit on hits only, obtaining coefficients h = (w, r, m) for output weights, executable priorities including the grammar, and keyed votes. For any subset S of the three families fit from scratch the common penalty and two terms.

    sum_{success i} − log p_i(v)
    + sum_{failure i} − log(1 − .9999 p_i( v_S, h_{complement of S} ))

The parameters v in all three families remain free on hits. Hold the remaining families at h on the second term. At empty S this is the positive fit plus an additive constant, and with all three families it is the binary fit. Without the constant both endpoints must reproduce the corresponding proposals in 337. All eight fits will be serialized, and the CPU replay will evaluate both terms, the common penalty and the outgoing decisions before grading them.

In the second term the learner that processes a failure sees an entire proposed graph. Other components may change indirectly through the fit on successes. There is no claim of privacy or total independence between components. Interpret each contrast as a switch in the objective. Estimate the gap between the two endpoints, the gain of each singleton, the gain of each two-family set, the benefit of opening a family last and the three Shapley contributions. Compare them to 337 on the same two fixed logs. Use the 433 and 711 development requests, bootstrap by tool set, all settings from 336. These are exploratory and conditional on the streams. No new verification. If routing matters, follow up by changing the collection policies and equalizing the recipient archive size.
