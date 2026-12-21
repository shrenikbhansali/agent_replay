# Coverage bias before the agent takes its first learning step

[Plan](382_archive_pre.md) · [Analytic calculation](../src/archdiag.py) · [Data](../results/skills/spider/learn348/teaching381/diagnostic382/observations.csv) · [Policy tables](../results/skills/spider/learn348/teaching381/diagnostic382/policies.csv) · [Learning experiments](384_loop_pre.md)

On each of the same 5,747 past training questions, evaluate every possible submission from the original three drafts D, G and E. The grades are available to the analyst for measuring the alternative collection policies. The proposed agent would receive only the response to its submitted action. This analysis integrates over all action draws with the original fixed weights. No archive constructed with these extra grades enters training.

### One answer per unordered bag

The D G E panel at 7B covers 3,111 of 5,747 questions with all orders admitted. In 65 questions two distinct ordered result sequences correspond to the same bag. Keeping the incumbent's ordering if relevant, otherwise the earliest ordering within each such bag, reduces coverage by only six questions to 3,105. The remaining answers are mutually exclusive as required in [381](381_simulation.md). Among the covered tasks, 1,077 were solved by exactly one retained procedure and the incumbent missed 396. At 1B there are 1,124 covered questions originally, ten with ambiguous orderings, and 1,119 covered after this change, with 639 unique successes and 142 incumbent misses. The four-slot alternatives lose five covered questions at each size. For the D M X and D G M development panels in 3731 after either D or M training, this reduction loses between zero and three of 1,244 questions.

### Which examples are represented?

Service success is expected correct submissions as a fraction of all requests. Records is expected count retained. The three archive shares divide the expected number of retained tasks in each category by expected archive size. Single means exactly one retained proposal would pass. Miss means the incumbent was wrong. D wrong uses the actual typed answer even if a different order was retained. An always-deployed incumbent cannot supply a positive record for its own missed cases. Uniform slot and uniform class differ when multiple procedures agree. Explore assigns 1/3 to each alternative, the rest to the incumbent. Balance makes exactly the same submissions as Explore, retaining each approval j with probability 1/(3p_j). No capacity cap is active in this table.

| Size, policy | Service % | Records | Single % | Miss % | D wrong % |
|---|---:|---:|---:|---:|---:|
| 1B incumbent | 17.00 | 977 | 50.87 | 0 | 39.30 |
| 1B uniform slot | 17.26 | 991.83 | 53.32 | 6.70 | 44.31 |
| 1B uniform class | 17.16 | 986.17 | 53.91 | 7.03 | 44.55 |
| 1B Explore | 17.12 | 984.00 | 52.95 | 4.81 | 42.89 |
| 1B Balance | 17.12 | 373.00 | 57.10 | 12.69 | 46.74 |
| 7B incumbent | 47.14 | 2,709 | 25.14 | 0 | 19.97 |
| 7B uniform slot | 45.33 | 2,604.83 | 27.17 | 6.20 | 23.62 |
| 7B uniform class | 44.62 | 2,564.17 | 28.57 | 7.27 | 23.78 |
| 7B Explore | 45.39 | 2,608.67 | 27.28 | 5.06 | 22.80 |
| 7B Balance | 45.39 | 1,035.00 | 34.69 | 12.75 | 28.05 |

Every covered record has exactly the same write probability under Balance, as confirmed in the full per-case checks of job 7807948. The 7B result illustrates the cost. Compared to always serving the incumbent the rate of correct submissions declines by 1.75 percentage points, and uniform exposure to the full covered set leaves 1,035 expected approvals for the weight update. At half this write rate, 7B achieves 46.26% with 517.5 expected admissions. The marginal archive shares are preserved. Lowering the rate does not increase service at 1B in this example. The 1B incumbent is a worse choice than several randomized policies.

A fairer archive in this particular sense need not give more useful training examples. For instance, a rare isolated success may not generalize or may exploit an accidental equivalence on the database instance. A strong comparison allows a naturally collected archive to use every approval and reports both collection and deployment results.

