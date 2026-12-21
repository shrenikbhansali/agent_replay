# Same user request, opposite learned profiles

15 December at 22:24 UTC. CPU 7777141 checked 33 OLMo 2 1B histories including 15,045 paired item scores. 16 H100 and 17 H200 jobs, 7,418 GPU seconds. [Protocol](152_profiles_pre.md), [verification](152_profiles_audit.md), [means](../results/cl/profiles_olmo1/rates_means.csv), [comparisons](../results/cl/profiles_olmo1/effects_means.csv), [costs](../results/cl/profiles_olmo1/cost.csv). Adapted [HorizonBench](https://arxiv.org/abs/2604.17283), not its standard evaluation. These are choices between provided responses. The initial learner sees both explicit profiles on each first case. It sees no prior assignment to the subsequently registered value on B.

For each split the same model is trained twice with opposite newly registered profiles. D, F, M and J in the table require success in **both** histories on the very same strings. D is ordinary choice. F changes reply with the live applicable profile. M includes ordinary, unrelated list and two archive variants. J requires all twelve correct. Responses are chosen by adding margins over both orders of options. An answer that never depends on weights or an external default must fail paired D. A stores defaults throughout. Initial F on B is 84.9 on the first case and 72.5 on a separate case for the same attribute.

| Registration or route | Paired D | Mean F | Paired F | Paired M | Paired J | Extra case J |
|---|---:|---:|---:|---:|---:|---:|
| Blank |91.8|78.0|68.4|56.0|35.4|3.7|
| Unrelated |91.8|77.6|68.3|60.6|38.0|7.6|
| Confirm |84.0|81.4|72.8|22.6|9.4|0.9|
| Mixed |72.1|88.6|83.8|38.0|31.4|3.4|
| Full replay |87.0|95.0|93.0|34.5|31.2|2.6|
| Unrelated, current with explicit routing |91.8|77.6|68.3|91.8|63.0|14.3|
| Unrelated, route to initial and current |91.8|84.9|84.9|91.8|78.9|17.1|
| Registered value supplied to initial model |84.9|84.9|84.9|84.9|84.9|72.5|

**The main forgetting and transfer tests fail.** Paired F loses 16.6 rather than 20, mean F loses 7.3 rather than 10 and Unrelated differs from Blank by −0.1 rather than −10. A initially has just 7.4 J despite 75.4 F. Subsequent training improves A J to 58.4 under Unrelated. Specific B replies can be memorized. On distinct cases paired D tops out at 23.0 and J at 7.6 among direct systems. Even the two-model dispatcher falls to 17.1 J. Treat the initial model with access to the registered profile as a privileged baseline. It knows the stored *value*, then must select among natural replies. It does not know the answer position.

Full replay uses 31,816,298 B-phase input tokens across six trainings vs 20,901,482 for Unrelated. It improves paired F by 24.6 [22.8,27.1] but **lowers** J by 6.8 [−12.9,5.3 in signed differences]. Mixed yields +15.4 paired F and −6.6 J. The routing hypothesis passes. Current-only routing adds 25.0 [19.0,35.6] J to Unrelated by explicit condition checks, while using the initial model on matching records adds 40.8 [36.7,47.7]. Requiring both display orders reduces Unrelated J from 38.0 to 12.7 and routed J to 57.0. Giving users equal weight instead of attributes yields 37.3 and 77.6. Use the trusted external store when available. These results are a boundary on claims about learning a person's persistent preferences.
