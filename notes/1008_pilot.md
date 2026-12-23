# Joint or separate practice for two kinds of conflict

[Protocol](1008_pre.md) · [two models](../results/program/1008/tri.json) · CPU 7881488, 7881529. Development. OLMo 3 7B and Granite 8B, with the same 420 inserted-state diagnostics per fit. Every cell requires exact success with both retained values and both orders. N changes names, V changes a value. Joint credits clean and double-conflict inputs. Separate credits only the single conflicts. Independent splits mass across all four.

| Practice | Clean | N | V | N and V | All sixteen |
|---|---:|---:|---:|---:|---:|
| Joint | 69.17 | 30.95 | 61.55 | 28.81 | 20.24 |
| Separate | 63.93 | 34.64 | 62.02 | 27.98 | 18.69 |
| Independent | 67.14 | 31.67 | 63.57 | 28.10 | 19.29 |

The primary double-conflict difference Joint − Separate is **+0.83 [−0.83, 2.50]**, with −2.38 and +4.05 by fit. Both agents still struggle on this combined test. Known mapping raises it to 42.38 versus 42.98. There is no compelling evidence here that concurrent exposure is required for learning to handle both changes. There is also no equivalence result.

The predeclared interaction contrasting the two trained cells against the untrained ones is +5.12 [3.45, 6.85], +3.69 and +6.55 by fit. Much of this comes from clean performance, which differs by +5.24 [3.45, 7.14], and the name-only cell, where Joint loses 3.69. A learner responds to co-occurrence even when that co-occurrence offers little benefit on the most demanding condition. Prioritize the simpler and stronger 1000–1012 comparisons as a paper centerpiece.
