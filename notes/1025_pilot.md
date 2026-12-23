# Where the next advantage travels

22 December 2026. [Design](1025_pre.md) · [two learners](../results/program/1025/two.json) · [OLMo 3 only](../results/program/1025/o37.json). One realized first update per learner. Development, no new confirmation. The student and collector each start from either ordinary T or conditionally independent I in 1001. Every second-round update uses ordinary replay of the chosen collector's approvals from 305 additional practice requests. **The columns name the collectors**. This differs from [1011](1011_pre.md), where the second letter names the next training policy.

| Starting adapter | T stream X | I stream X | I stream minus T stream |
|---|---:|---:|---:|
| T | 55.41 | 65.55 | +10.14 [7.98, 12.34] |
| I | 55.96 | 58.56 | +2.60 [0.95, 4.30] |

Starting from T, changing the collector helps both fits (+10.27, +10.00). C −1.30, direct D +2.81, after alias translation +1.30. Starting from I the gain is +3.29 and +1.92. Holding a T collector, starting at I instead of T is worth only +0.55 [−1.16, 2.27]. Holding the I collector it costs 6.99 [4.99, 8.96]. The interaction is −7.53 [−9.99, −5.14]. A stronger initial learner and a better experience stream need not stack.

Averaging the two contrasts in each direction gives +6.37 [4.83, 7.91] through the changed experience stream, −3.22 [−4.61, −1.81] through the changed starting weights. They sum to the same-stream comparison of +3.15 for IT versus TT from 1011. The weight term is +0.21 for OLMo 3 7B and −6.64 for Granite 8B. It also contributes +4.62 on direct D. This arithmetic is an exact split of a realized two-by-two table with equal weighting. It is sensitive to endpoints and to the realized streams.

The stream contrast includes changes in which tasks are represented, number of approved responses, margins and pairing. [1035](1035_pre.md) isolates the common task subset and reassigns exposure. All intervals are paired over 320 development dialogues conditional on fitted agents. No new evaluation dialogues, and no estimate of variation across fits.
