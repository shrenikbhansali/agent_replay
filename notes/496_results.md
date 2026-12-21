# The earlier action available to a dialogue agent

20 December 2026. [Design](496_pre.md) · [source audit](495_results.md) · [receipt](../results/program/496/seal.json) · [grades](../results/program/496/graded.json).

All 934 conversations were evaluated from the training sources. The same frozen OLMo 7B policy sees the original schema and all requests through the current turn. The submitted SQL is compared with the reference by bounded local execution. The next reader may see the preceding proposal, never the gold query or its correctness.

| Corpus | First turn | Follow-up | All turns | Every turn right in dialogue |
|---|---:|---:|---:|---:|
| SParC | 288/541 (53.23%) | 252/996 (25.30%) | 540/1,537 (35.13%) | 46/541 (8.50%) |
| CoSQL | 181/393 (46.06%) | 333/956 (34.83%) | 514/1,349 (38.10%) | 41/393 (10.43%) |

First and later turns differ in difficulty and content. Their gap does not measure the effect of memory. In [the repeated wording audit](../results/program/496/same_wording.csv), 25 of 42 SParC and two of four CoSQL groups marked valid have more than one reference signature. These are small checks of ambiguity. They cannot estimate how many items require conversational context.

[Study 497](497_pre.md) intervenes on what a subsequent reader can do with an action from this fixed history. Its value for continual learning depends on a later test using new conversations and independently updated agents. These results concern a 22-database laboratory cohort only.
