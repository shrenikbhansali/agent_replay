# When does episodic decision memory add value?

20 December 2026 · [Plan](544_pre.md) · [Memory](../src/case543.py) · [Live implementation](../src/operate544.py) · [Paired results](../results/program/552/olmo7/U1/all/comparisons.csv) · [Calls to memory](../results/program/552/olmo7/U1/all/usage.csv) · [Changes](../results/program/552/olmo7/U1/all/divergence.csv) · [Means](../results/program/552/olmo7/U1/all/means.csv).

Same 840 training-source games as the earlier rollout experiment. OLMo 2 7B Instruct trained on uniform command sampling (U). A retrieval can bind past actions to the current menu. It must meet the confidence criterion. S first tries the learned executable procedure H. D uses the same trigger as S but takes its votes from a fixed set of records unrelated to the current observation. D can still abstain. Y uses literal actions behind H. E offers structured memory to the actor without a procedure. P is the same actor alone.

| Environment | Games | P wins | H | S | D | Y | E | H → S mean reader calls | S retrieval attempts → actions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALFWorld | 120 | 101 | 99 | 99 | 93 | 99 | 101 | 11.07 → 10.57 | 1,315 → 47 |
| BabyAI | 336 | 203 | 207 | 210 | 180 | 206 | 208 | 6.19 → 4.45 | 2,084 → 590 |
| WebShop | 384 | 77 | 119 | 117 | 117 | 119 | 103 | 1.00 → 0.74 | 384 → 99 |

The primary test S minus H is **+0.12 points** [−0.94, 1.25] in equal-domain success and **−0.83 reader calls** [−1.17, −0.57] per request. S minus D is +4.64 points [2.17, 7.34], mainly on the grid. S minus Y is +0.22 points [−0.58, 1.09]. E minus P is +2.75 points [0.99, 4.51] with −3.99 reader calls [−4.43, −3.55]. All intervals condition on one training draw.

Memory behind procedures saved model calls, but the comparison added 3,783 retrievals and 18,915 record reads over all 840 games. Time, CPU access and memory size must accompany any efficiency claim. S and D had identical WebShop success per episode and 377 of 384 games even had identical command trajectories. Seven differing paths did not change full success. A low score of an unrelated substitute alone can make memory seem especially important. Compare with simple abstention.

These are observations on a fixed actor and memory archive. They do not establish that changing memory contents over time causes an improvement. That question needs the next study's crossed versions and independent first attempts.
