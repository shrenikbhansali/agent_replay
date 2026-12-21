# Can the agent recover its practiced display without knowing the answer?

21 December 2026, 03:14 UTC · [Plan](861_pre.md) · [Frozen choices](../results/program/861/checked.json) · [Scoring](../src/repair862.py) · [Background](860_literature.md)

**For a frozen 7B agent with a history of specialized rehearsal, restoring a likely practiced tool-list order raises exact calls from 52.77% to 55.79%.** The 3.02 point advantage [0.06, 4.68] is over the better of two fixed orders chosen after seeing outcomes for each fit. An otherwise comparable agent taught both orders scores 55.85% with a fair random order. This is a possible repair for an existing learner. Training robustly from the start remains a strong and cheaper option at inference.

## How the harness chooses

For each of the agent's 100 archived requests, store one bit for the order the corresponding tool used in rehearsal. Where neither order predominates, default to ascending. Retrieve a similar request with E5. Show the ordinary complete list in the stored order. The model sees no retrieved text, method, prediction of a service, example answer or indication of the history. The harness only needs the request embeddings and one bit per record after index construction. It must encode each query. A lookup uses far more storage and compute than just the extra 100 bits. A lexical search is a cheaper alternative.

We matched sealed decisions to the existing outputs from [the order and access experiments](748_replication.md). There are 1,169 requests for 50 tools, weighted equally by tool. The OLMo 2 7B estimate averages 18 frozen fits from three initializations and six assignments, with three separate models trained both ways. For each other backbone there are six such fits and one balanced model. The controlled histories are deliberately specialized. They and these development requests informed the hypothesis. This policy estimate uses the same outputs that would be selected by resolving a lookup before decoding, subject to numerical changes in a new inference batch. It is not a new end-to-end timing test.

## Holding every name and token count fixed

| Model | Recover order | Better constant order per fit | Paired change (pp) | Trained both, random order | Trained both, better order |
|---|---:|---:|---:|---:|---:|
| [OLMo 2 7B](../results/program/862/olmo7/effects.csv) | 55.79 | 52.77 | **3.02 [0.06, 4.68]** | 55.85 | 56.14 |
| [OLMo 2 1B](../results/program/862/olmo1/effects.csv) | 50.13 | 45.72 | 4.40 [1.15, 6.40] | 49.35 | 50.14 |
| [OLMo 2 13B](../results/program/862/olmo13/effects.csv) | 57.17 | 54.39 | 2.78 [0.37, 3.97] | 57.64 | 57.81 |
| [Zephyr 7B](../results/program/862/zd/effects.csv) | 59.43 | 57.10 | 2.33 [−0.10, 3.44] | 59.18 | 59.31 |

At 7B each of the 18 deployed fits improves over its own better fixed renderer. The averages for the three seeds are +3.06, +2.97 and +3.04. Replaying both orders from the start and using the same query-dependent order as the specialized agents gives 56.07. The difference between the routed agent and a balanced agent with uniformly random display is −0.06 [−1.60, 1.38]. We cannot infer equivalence. The lower bound against the favorable fixed control is close to zero. It includes selection of the better constant inside each of 10,000 draws of the training pairs within cohorts, one fixed unpaired skill and 13 resampled final skills. Intervals describe variation over the enrolled tasks for fixed trained histories.

## How much of this is lookup quality?

* Using a random order on the specialized agents gives 51.87%. Showing the opposite of the retrieved order gives 47.94%. The contrast between E5 selection and its reverse is 7.85 points [3.51, 12.20]. The same lookup with a different assignment's bits gives 50.39%, behind by 5.40 [2.08, 8.89]. These controls keep the memory search fixed.
* E5 picks a record with the correct tool 85.50% of the time. The selected model's tool accuracy is 87.8%. Copying the entire nearest call gives 37.97% exact success. Substituting just its method in an otherwise unchanged parsed response gives 51.74% under the selected renderer, below ordinary selection by 4.06 points [1.50, 7.20]. This substitution does not re-decode the arguments. The comparison to a full demonstration in the generation prompt has a different token budget.
* On the 833 requests for the 36 specialized tools, E5 recovers the practiced display in 93.58% of cases. Recovering a bit can be easier than finding the exact tool. Exact accuracy on that panel is 52.84% versus 48.51% with the stronger constant. On its 176 nonempty new calls, 26.18% versus 23.72% gives +2.46 [−0.17, 4.03]. The lexical version over all 50 tools reaches 54.66%, or +1.89 [−0.58, 3.07].
* When choosing whether to show the list at all, E5 selection scores 55.83% versus 50.80% for the better constant, +5.03 [1.87, 7.58]. The analogous changes are +5.85, +5.24 and +3.35 points for 1B, 13B and Zephyr. This second experiment allows a change in input length. In the order comparison the 7B model reads 498.14 input tokens and generates 16.25 per request on average under the selected display.

[All policies](../results/program/862/olmo7/means.csv) · [Per fit](../results/program/862/olmo7/fits.csv) · [Route fidelity](../results/program/862/olmo7/routing.csv) · [Other metrics and tokens](../results/program/862/olmo7/details.csv)

## Checks

The [choice stage](../src/remind861.py) fixed both retrieval rules before joining them to score tables. Check 7859165 stopped while reconstructing the known upper comparison. The diagnostic code reversed a zero bit for tools with no unique assignment. Both signs were zero, violating its complement check. No result file was emitted. Reconstructing on the 36 paired tools gives those 14 tools zero weight. We explicitly assigned them the default positive bit for that reconstruction and reran the [complete estimator](../logs/ed-remedy862-7859171.log). The deployment choices and primary estimand did not change. Both earlier matching contrasts and the balanced estimates, including previously unseen calls, are reproduced for all four model sizes and families before output.
