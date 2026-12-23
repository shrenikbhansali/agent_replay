# The opportunity to use a shortcut does not ensure the learner takes it

[Protocol](1081_pre.md) · [worker](../src/style1081.py) · [analysis](../src/report1081.py) · [two models](../results/program/1081/two.json) 7887531. OLMo 3 7B and Granite 8B, seed 107301. Earlier checks [7887390](../results/program/1081/one.json) and [7887470](../results/program/1081/initial.json) use subsets of these fits. Development.

For each of 602 and 710 accepted suffixes, every combination of any two of the three complete text blocks receives exactly one quarter of the weight of that response. Each token sequence factors into three fragments determined by one block apiece. The shortest variable middle fragment is ten tokens. Thus even all ordered pairs of token occurrences have equal weighted counts for each target. The schedules with four of eight rows active either reward copying if the styles of the edit and current documentation match, or copying if they differ. The correct action always follows the actual convention in each document.

**Prediction.** If the learner used the arbitrary style shortcut, flipping the training rule should reverse the preference to copy in matching styles. The estimated half-difference of these effects is **+0.11 [0.05, 0.18] points** on the two practiced tools, against a possible 100 points. Its magnitude defeats the proposed substantive interpretation. It is +0.14 on OLMo and +0.08 on Granite. High coverage of the actual conversions may make the style association redundant here.

| Credit | All 32 familiar executions | Original eight | Reword earlier only | Reword current only | Reword both |
|---|---:|---:|---:|---:|---:|
| Copy for matching styles | 97.75 | 99.00 | 38.50 | 24.00 | 6.25 |
| Copy for differing styles | 95.25 | 98.25 | 47.25 | 30.75 | 3.25 |
| Full | 98.00 | 99.25 | 48.00 | 36.50 | 11.50 |

All 32 requires all eight calls in all four styles built from the training vocabulary. The last three columns replace one or both documents with earlier [1071](1071_pilot.md) paraphrases that were absent from all practice. Those columns each require all eight executions. The contrast between new combinations of familiar language and the unseen words is much larger than the effect of the deliberately available shortcut. The two sparse conditions both score zero on all 32 for the other two operations and zero on their eight calls with both descriptions reworded. Clusters resample fixed groups within operation. Two forms of the instructions are insufficient to estimate performance over novel writing styles in the wild.
