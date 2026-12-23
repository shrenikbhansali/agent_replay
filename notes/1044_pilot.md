# Does learning from interleaved records sharpen consistency across orders?

[Design](1044_pre.md) · [Token verification](1044_token_check.md) · [Worker](../src/accept1044b.py) · [Report](../src/report1044c.py). Development only. OLMo 3 7B and Granite 3.3 8B. The 350 pairs contain 500 Natural and 200 A cases from [981](981_pre.md). Each has its own dialogue and earlier record, with both cases shown in an invented two-list layout. Comparisons use paired resampling of case pairs with fits fixed. Separate approval and test dialogues.

[One fit](../results/program/1044/o37tv2.json) and [two](../results/program/1044/two.json), CPU 7883504 and 7883562. [Adding Uniform](../results/program/1044/twouniform.json), CPU 7883578.

| Training | Different order | Matched order | Only asked case shown | All 4 layouts per request | All 8 per pair | Any layout per request |
|---|---:|---:|---:|---:|---:|---:|
| Before replay | 29.07 | 37.64 | 63.50 | 13.21 | 3.14 | 54.50 |
| Replay T | 61.39 | 64.00 | 68.71 | 50.29 | 27.14 | 72.57 |
| Independent I | 63.36 | 65.14 | 69.29 | 53.50 | 30.43 | 72.86 |
| Uniform | 67.54 | 68.89 | 69.64 | 60.21 | 36.29 | 75.21 |

The primary I − T contrast on differing order is +1.96 [0.96, 3.00], by fit +2.57 and +1.36. On the 661 detectable rival values the corresponding copy indicator changes −0.04 [−0.19, 0.11]. Uniform − T gives +6.14 [4.89, 7.43] full calls and −0.23 [−0.42, −0.08] on the copy indicator. Getting all eight decisions correct rises 9.14 points. The effect of independent pairing is much smaller here than on the changing method names of [1012](1012_pilot.md). The stronger intervention also changes exposure to each position on a request. Cheap filtering with a perfect case ID beats even Uniform in direct accuracy. Evidence supports better consistency on a constructed multi-case display. It provides weak support for an explanation based on literal copying.

CPU 7883488 rejected a comparison of all approval patterns against patterns *among trained cases*. The latter excludes every 0000 case. The report now requires all positive patterns to match, the precise omitted count and all 744 cases accounted for. No learner or fitted output changed. [Token checks](1044_token_check.md) verify equal weighted counts at case level for each corresponding contrast. Individual rendered token counts need not be identical.
