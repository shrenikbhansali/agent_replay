# A household procedure accounts for most of the apparent agent ability

20 December 2026. [Design](519_pre.md) · [population](518_results.md) · [static procedure](../src/procedure519.py) · [language reader](../src/home519.py) · [verification](../src/verify519.py) · [unconstrained controls](526_results.md).

We audited 120 acquisition games from ALFWorld training, 20 per task family across 48 rooms. Count a game once at each deadline, giving every failure a zero. Each language model either chooses from the full public command menu at each step, or chooses where to look when asked by a fixed controller. That controller implements all other actions. The two cheapest controls use the same controller with a stable hash order or human-authored place preferences. No policy updates itself here.

| Action policy | Wins at 10 | At 15 | At 30 | At 50 | Mean commands | Mean LM calls |
|---|---:|---:|---:|---:|---:|---:|
| [Fixed, hash](../results/program/519/fixed/both/summary.csv) | 40 | 69 | 103 | 112 | 17.9 | 0 |
| [Fixed, human preferences](../results/program/519/fixed/both/summary.csv) | 84 | 101 | 117 | 119 | 10.2 | 0 |
| [OLMo 1B, location](../results/program/519/olmo1/search/summary.csv) | 37 | 66 | 101 | 114 | 18.5 | 9.83 |
| [OLMo 7B, location](../results/program/519/olmo7/search/summary.csv) | 34 | 63 | 100 | 116 | 18.0 | 9.33 |
| [OLMo 13B, location](../results/program/519/olmo13/search/summary.csv) | 36 | 71 | 95 | 116 | 18.4 | 9.95 |
| [Zephyr, location](../results/program/519/zd/search/summary.csv) | 35 | 70 | 97 | 111 | 19.2 | 10.51 |
| [OLMo 1B, full menu](../results/program/519/olmo1/direct/summary.csv) | 0 | 0 | 1 | 2 | 49.8 | 49.81 |
| [OLMo 7B, full menu](../results/program/519/olmo7/direct/summary.csv) | 7 | 9 | 11 | 12 | 46.2 | 46.24 |
| [OLMo 13B, full menu](../results/program/519/olmo13/direct/summary.csv) | 7 | 9 | 12 | 15 | 45.6 | 45.63 |
| [Zephyr, full menu](../results/program/519/zd/direct/summary.csv) | 6 | 7 | 9 | 14 | 46.6 | 46.57 |

The strongest control nearly saturates this **training** slice at 50 commands. Shorter budgets expose a large difference in efficiency. The controller with human priorities wins 32 more cases than hash order at 15 commands and seven more at 50. Reader-assisted location search has little advantage over the hash order. The language reader alone struggles even when syntactically legal choices are enforced. Interpret these as results for the prompt, controller, simulator conventions and the development sample used here. Human-authored procedures benefit from knowing the task structure. Tests of agent learning must include their performance and the cost of deriving any such procedure. The same 119 successful human-priority games feed the common archive in [531](531_results.md).

