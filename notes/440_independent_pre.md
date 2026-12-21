# Is using two independent training runs enough?

December 17 at 15:26 UTC. [Assignment experiment](438_marginal_pre.md). Development analysis after seeing 438 at 1B and 7B. We now know the coverage and selection effects of mixing D and M training in a given optimizer draw. We do not know the effect of instead combining ordinary independent optimizer draws. Keep every draw, all outcomes and the same probe and development questions. At 13B the 438 grading is running.

Form a population of six adapters per size. Each adapter has a training condition (direct or with retrieval) and an optimizer seed (one of three). The draws for the two training conditions within a seed were paired. For a request, choose uniformly among six possible adapters to make calls two and three. The first call is always greedy. Its adapter is chosen using one of the following rules.

| First adapter | Same seed | Different seed |
|---|---|---|
| Same training | Same adapter | Other seed with the same training |
| Other training | Other training at the same seed | Other seed and other training |

The other seed is uniform over the remaining two. Consequently each of the three slots has exactly the same marginal distribution in all four populations, conditional on each request. The last three require two adapters, on average two calls to one and one to the other. Selecting a different seed controls for specializing different versions as well as the expense of a second independently trained adapter. With the first call greedy it does not introduce a change in sample-to-sample token RNG between slots. The control is still conditional on the six realized weights. Check separately for D and M when the same training is used throughout.

The primary contrast on the three retrieval calls (MCE) changes the training of the first adapter while *holding independent seeds fixed*. Compare other seed and other training with other seed and same training. Report submitted accuracy with one fitted choice per configuration, coverage, vote, individual means, redundancy and missed coverage. Use the same historical one-bit selector as in 438. Average over every combination with the specified probability on each question. Use the paired database bootstrap with fixed models. Compare 7B to 1B and 13B, include direct repetition DAB and three greedy prompts DMX as controls. Report both differences at a shared seed as well as the interaction and the separate D and M baselines. The shared-seed rows must reproduce 438 exactly.

This question is relevant to design. A diversity benefit that two independently trained versions of the same procedure already achieve gives little reason to store two different kinds of updates. If the conditions offer complementary behavior beyond the seed change, the hard question becomes whether an agent can find and exploit that difference from its own history.
