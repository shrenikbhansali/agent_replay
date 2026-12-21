# Enrollment for the first six learning blocks

20 December 2026 · [Protocol](547_pre.md) · [Split code](../src/timeline547.py) · [Local enrollment receipt](../results/program/547/enrollment.json) · [External teacher controls](548_pre.md).

CPU job 7847227 fixed interleaved I, blocked B and reverse-block R on exactly the same 2,400 request keys. Each of six blocks contains 96 household games, 112 grid games and 192 shopping games. The 528 repeat probes are disjoint in request identity and never part of the learning blocks. The group assignment digest is `344a7320bd9a0e909e364a2b1b30c5cd7745bbca3be4cbb4cd3fcfa207f9a514`.

| Environment | Attribute | Distinct in learning | Distinct in probes | Shared | Probe episodes with unseen attribute |
|---|---|---:|---:|---:|---:|
| ALFWorld | Room | 55 | 41 | 41 | 0 / 120 |
| ALFWorld | Target object type | 46 | 36 | 35 | 2 / 120 |
| ALFWorld | Family | 6 | 6 | 6 | 0 / 120 |
| BabyAI | Level | 28 | 28 | 28 | 0 / 168 |
| BabyAI | Seed | 24 | 6 | 0 | 168 / 168 |
| WebShop | Query group | 195 | 128 | 124 | 4 / 240 |
| WebShop | Product | 1,152 | 240 | 0 | 240 / 240 |

This is a **within-distribution continual acquisition study**. Different requests frequently depend on similar operations. Counts compare only enrollment within this wave. Any additional initial archive must also be considered when measuring novelty. The blocked order changes which families appear early. It does not create more independent examples. Room and category transfers from the [ALFWorld](518_results.md) and [WebShop](521_results.md) reserves, published benchmarks and the official AgentCL stream remain separate tests.
