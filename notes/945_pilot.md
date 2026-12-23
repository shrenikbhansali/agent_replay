# When the right call uses the wrong language

22 December 2026. First 94301 parents. [945 protocol](945_pre.md) · [951 paired analysis](../results/program/951/five.json) · [request transitions](../results/program/951/switch_five.json) · [direct mapper](955_results.md). CPU 7879563 and 7879600. The agent sees a new service menu. F provides just that menu, E adds two retrieved old example conversations and their corresponding old calls, W adds an explicit warning to E, C translates just the two answers to current names with the known map. The menu, user, histories, retrieval set and values remain fixed within a comparison. Reconciled columns re-score the original outputs after exact name substitution, retaining every payload. L is the same agent answering in the complete original interface, including retrieval.

| Agent | F | E | W | C | F reconciled | E reconciled | Old L translated by correspondence solver with full public descriptions |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B |47.40|10.82|10.41|61.64|49.32|60.96|73.29|
| Granite 3.3 8B |4.66|0.27|0.00|35.62|74.52|87.26|91.78|
| OLMo 2 7B |22.19|1.10|1.23|49.04|36.85|58.36|67.53|
| OLMo 2 13B |39.73|2.88|3.01|59.18|47.67|61.92|73.15|
| OLMo 3 32B |68.77|24.11|24.66|76.58|71.51|75.75|80.82|
| Equal model |36.55|7.84|7.86|56.41|55.97|68.85|77.32|

**Two opposite effects.** Adding the old examples to F changes directly usable exact calls by **−28.71 pp** [−31.14, −26.28]. A warning recovers 0.03 pp [−0.32, 0.37] relative to E. Replacing only the example answers with translated versions adds 48.58 [45.39, 51.68] relative to E and 19.86 [17.98, 21.76] relative to F. After using a privileged map to reconcile both F and E generated calls, the estimated effect of those *same stale examples* is **+12.88 pp** [10.85, 14.92]. All five directions agree. An invalid-schema fallback to the menu alone gives 36.96%. Many calls already contain the right payload. The strong direct correspondence baseline can preserve the original solver's 77.32% because all method and field matches were recovered. It uses stable service identities and additional public descriptions.

**Accounting.** Let A denote direct exactness, R denote exactness after reconciliation and G = R − A. Because a correct current call is preserved, G is a nonnegative indicator. Therefore the difference in A equals the difference in R minus the difference in G, pointwise. Here G rises by 41.59 pp [39.06, 44.10], outweighing the gain in R. This identity audits the source of a change. It is not a stochastic theory or an observation of the model's latent plan.

| With menu alone ↓ / with obsolete examples → (% of all model-call pairs) | Unrecovered | Reconciled only | Directly exact |
|---|---:|---:|---:|
| Unrecovered |25.45|17.75|0.82|
| Reconciled only |1.18|18.22|0.03|
| Directly exact |4.52|25.04|6.99|

Of 29.56 points switching from directly right to wrong, **25.04 points (84.7%)** are now correct after only the name mapping. Separately, 18.58 more points of previously unrecovered answers become recoverable, and 5.70 switch the other way. These are distinct records. The same request cannot both lose direct accuracy and gain reconciled accuracy. On 168 invocations whose original method appears in neither retrieved call, the raw change is still −11.2 pp, with a reconciled gain of 3.8. The remaining 562 requests show −34.0 and +15.6. This conditional split is descriptive. A matched history swap is the next causal test.

All results are on human-authored SGD-X training variants 2 and 3, 730 calls across 320 dialogues in the 942 split. They establish exact invocation behavior for known call boundaries and invariant semantics under a one-to-one rename. They do not establish utility on a long-horizon task or arbitrary API changes. The 95% intervals resample dialogues jointly across fixed models. Assess sensitivity to services, histories and collectors before selecting a lead claim.
