# An agent can get the channels right until the manual lists them backwards

[Plan](1098_pre.md) · [prompt construction](../src/mention1098.py) · [report](../src/report1098b.py) · [five students](../results/program/1098/families.json) 7890270. Development. No more training. Take the 10 existing [1093](1093_pilot.md) students from the full Left and Right histories and use the same operation prefix. The current service needs a particular array of numbers. Stating which position stores which color in either direction leaves that array unchanged. Earlier documentation has an independent choice of direction.

**History is visible under new wording.** With the original instructions on these 40 color pairs, Left and Right copy on 50.00 and 49.75% of trials. With six new families and four orders per family they copy on 45.58 and 28.27%. The difference of **+17.32 [16.59, 18.05]** points meets the 10-point threshold. All calls parse and set the requested dimensions. The copy differences by student are −9.92, +12.10, +44.43, +43.61 and −3.63 points in order Granite, Phi-4, OLMo 2 13B, OLMo 2 7B and OLMo 3.1 32B. The directions across models differ. Individual success is 73.97 and 70.27% and success on all eight within a wording is 35.98 and 35.96%, respectively. This new result leaves the original prediction of a large familiar difference unsupported.

## What happens when the documentation changes direction?

Average over the two histories and five fixed students. F means stating the channel in each position from first to last, B means from last to first. The order specified by the service and the correct answer are identical across the four rows for each invocation. Opposite means the exact other image in this pair, including the requested dimensions.

| Earlier wording | Current wording | Correct pixels | Opposite | Copy previous |
|---|---|---:|---:|---:|
| F | F | 96.82 | 2.44 | 51.59 |
| F | B | 61.97 | 36.64 | 19.06 |
| B | F | 48.45 | 50.14 | 31.68 |
| B | B | 81.22 | 17.47 | 45.37 |

The **same versus different** contrast in accuracy is +33.81 [33.36, 34.27], positive for every student (22.07 to 41.82 points). The opposite image rises from 9.96 to 43.39% with different directions. These differences are compatible with relying on mention order. A stronger diagnostic says a pure comparison of color names would get every FF and BB right and produce the opposite on every FB and BF. The fraction of individual results consistent with that rule is 66.21%. It has **zero** fully consistent 32-call groups. A pure heuristic cannot account for the observations. Correct execution on all 32 averages only 1.17%, and no group passes all 192.

| Description template in code | Correct | Same minus different, pp | Left minus Right copies, pp |
|---|---:|---:|---:|
| slot | 72.70 | 32.50 | 17.69 |
| number | 72.46 | 34.30 | 16.64 |
| field | 75.64 | 31.25 | 16.95 |
| word | 68.45 | 32.16 | 18.02 |
| list | 70.77 | 37.62 | 17.69 |
| verb | 72.69 | 35.03 | 16.91 |

There are 48 different sentences or lists across roles, conventions and orders. The 7,680 invocations per fitted student history all concern the same 40 hash-selected pairs. Intervals use only these 40 units. [1100](1100_pre.md) manipulates the alignment of mention order in practice, keeping every conversion frequency fixed.

**Reporting correction.** First reports [one](../results/program/1098/open.json) 7889769, [three](../results/program/1098/three.json) 7889873 and [five](../results/program/1098/primary.json) 7890221 used the same key for the old alternate wording and some summaries of the new family called word. The latter were overwritten. The current report names every new template separately, asserts disjointness, and reproduces all shared summaries exactly, including both primary outcomes. Use the new report for every family. This correction uses the same generations and choices.
