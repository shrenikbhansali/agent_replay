# Learning when documentation and examples disagree

22 December 2026, 12:02 UTC. Development evidence. [Rehearsal design](957_pre.md) · [human revisions](945_pre.md) · [first three](../results/program/957/firsttri.json) · [previous-call assay](972_pre.md) · [first follow-ups](../results/program/972/o37.json). CPU analyses 7880090, 7880023. The paired intervals resample all 320 development dialogues (or the eligible follow-up dialogues) while holding the fitted models fixed. These analyses do not estimate variation over training runs or model families.

## The intervention

Both arms assign an identical canonical answer to each verified practice record. Both change the required answer and displayed menu to the same alternate human registry on menu-bearing training views and use the same unmodified answers on the other views. When the menu and two retrieved examples appear together, **Fresh** also translates the two examples. **Human** keeps the historical spelling inside those examples, making the demonstration disagree with the menu. Only the example calls in that one view change. Training targets and loss weights agree, but the marginal frequencies of example vocabularies differ. We address this in [974](974_pre.md).

| System, history 94301 | Old, no supports D | Old, full context L | New menu F | New menu, old examples E | New menu, translated examples C | E after known v0 repair |
|---|---:|---:|---:|---:|---:|---:|
| Parent B |64.25|77.53|24.75|4.06|48.77|68.86|
| Unmodified uniform U |79.50|82.88|30.64|3.65|52.24|74.98|
| Fresh |78.04|81.10|60.23|21.28|70.64|72.60|
| Human |78.86|80.23|60.87|59.95|69.27|64.70|
| Human minus Fresh, pp |+0.82|−0.87|+0.64|**+38.68**|−1.37|−7.90|

730 recorded target calls, 23 documented methods in ten services, two held-out registry variants. Each model gets equal weight. Under E, OLMo 3 7B goes from 13.84% to 59.32%, Granite 8B from 44.93% to 78.08% and OLMo 2 7B from 5.07% to 42.47%. The mean difference has a 95% dialogue interval of [36.13, 41.35] pp. Under F the difference is +0.64 [−0.46, 1.71]. Under C it is −1.37 [−2.64, −0.05]. Under L it is −0.87 [−1.89, 0.14]. Fitting Human improves E, but its E is still 0.92 pp **below** F. The corresponding two-vocabulary recovery score on E falls by 7.90 [5.73, 10.11] pp. Unseen names, including v1 outputs, do not get full recovery credit under this old metric. Future tests recognize all four human versions.

There is a significant practical alternative. If a matched historical interface, dictionary and no new functionality are available, historical L can be mapped directly. [955](955_results.md) found that a language model using additional field descriptions could reconstruct the necessary correspondences. A no-map policy is relevant when the old interface is unavailable or when the memory is in a third vocabulary. Report old-interface and translated baselines even there.

## Is it keeping information?

In 972, the model sees the previous successful call and the dialogue continuation. 195 recorded follow-ups require an edit plus a carried value. The 100 paired examples have exactly one different carried value in the previous call. Without that call every deterministic predictor gives the same response to both, and no pair can pass. Copying the entire previous action, even through a perfect map, also fails due to the edit. This panel tests selective retention, with correct previous state provided. It is not an interactive simulator.

| OLMo 3 7B | F | v0 state E0 | v1 state E1 | Other withheld variant X | Current C | Historical route with map L |
|---|---:|---:|---:|---:|---:|---:|
| Both correct out of 100, Fresh |0|3|3|7|25|50|
| Both correct out of 100, Human |0|18|13|16|24|44|
| Single original, Human (%) |18.46|30.77|29.23|31.79|43.59|54.36|

On the 100 pairs Human minus Fresh gains 15 [8, 22] pp with v0 history and 9 [3, 16] pp on X. On the 195 natural follow-ups the differences are 18.46 [12.90, 24.32] and 12.31 [6.84, 17.86]. The X paired difference after translating four vocabularies is +5 [−1, 11] pp. Further models and histories matter. Test [verified one-attempt interventions](975_pre.md), [minimal controls](976_pre.md) and transfer outside the ten domains. Include both the regime where retrieval is dispensable and the one where state is needed.
