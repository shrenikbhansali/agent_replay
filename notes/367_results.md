# Reusing old judgments to test a joint change

[Theorem and design](367_retests_pre.md) · [Algorithm](../src/labelprice.py) · [Exhaustive check](../logs/ed-math367-7806905.log) · [Replay](../src/auditcost.py) · [Counts](../results/skills/spider/learn348/refresh363/retests367/counts.csv) · [Study](364_results.md)

The target is the effect of the LoRA update on retrieval M relative to direct D. Each task has four binary outcomes per model. Joint means preserving the two interactions separately across both sizes of OLMo 2, before and after learning. The eight-action target recovers each of these outcomes. The sixteen-action target includes G and X too. Each input to the algorithm is the pattern of agreement between outputs in sequence and as bags, an indicator of failure for each unexecutable action, and optionally a single old judgment. The conditional worst case counts additional binary judgments that guarantee the answer even for the worst reference fitting that input. The simulation tests the most frequently proposed consequential class first, continuing only as needed. The costs omit model generation and running the programs. Every inferred result was verified against private grades.

| Target, 1,436 old tasks | Slots | Valid | Distinct valid ordered | Worst from scratch | Worst with log | Simulated with log | Free from scratch | Free with log |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Interaction at 1B | 5,744 | 2,353 | 1,514 | 1,116 | 447 | 433 | 627 | 1,106 |
| Interaction at 7B | 5,744 | 4,145 | 1,921 | 1,113 | 471 | 455 | 720 | 1,092 |
| Both interactions | 11,488 | 6,498 | 2,643 | 2,004 | 858 | 769 | 348 | 951 |
| Difference between sizes | 11,488 | 6,498 | 2,643 | 1,899 | 826 | 750 | 382 | 967 |
| Eight outcomes | 11,488 | 6,498 | 2,643 | 2,643 | 999 | 865 | 72 | 897 |
| Sixteen outcomes | 22,976 | 12,880 | 3,588 | 3,588 | 1,515 | 1,212 | 41 | 820 |

The log increases the fraction of interactions available together for free from 24.2% to 66.2%. Worst-case calls decrease by 57.2% conditional on the old answers. In this example, the **1,314 previously paid judgments plus 858** exceed the 2,004 needed to audit from scratch. Old feedback here was collected to complete tasks and to train the next model. Buying it solely for audit would require a different analysis. From scratch the simulation uses 1,621 checks for both interactions. On 1,244 separate development tasks with no available historical answers, the same interaction target needs up to 1,842 checks versus 2,453 for all eight outcomes. In simulation these cost 1,500 and 1,860. All development answers remain outside the learning algorithm.

The combinatorial argument was tested on 11,264 small cases, covering 30,004 realized paths through the protocol and 560 expected-cost comparisons with optimal decision trees. [Named log directory](../logs/) contains jobs 7806905 and 7806918. This counts verifier calls under the local binary evaluator. It does not show that inferring the missing cases from known ones is safe or that improved monitoring by itself makes an agent better.
