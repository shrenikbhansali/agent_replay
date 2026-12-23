# Which parts of a protocol heading do agents use?

[Protocol](1089_pre.md) · [generation](../src/bare1089.py) · [audit](../src/report1089.py) · [first learner](../results/program/1089/first.json) 7888763. Development. The caller has a complete current service profile. Only the two textual declarations presented to the model change. The caller always executes the model's numerical arguments on the authentic current service.

## First learner

OLMo 3 7B after independent weighting, first history. Among 200 geographic pairs, the model returns correct maps in all 16 presentations on 98% with the two original headings and 97% without either short identifier. An alternative order sentence, “For each point, enter longitude first and latitude second.” or its reverse, lowers all-sixteen to 45% with identifiers and 89% without. Keeping just the identifiers gives 0%. In that last condition all four A/C maps are correct on every pair and every B/C call returns exactly the other region. Both B and C use the same WMS version but different coordinate systems. All 16,800 new prompt outputs were checked.

A dictionary replaces the heading for C with that for A because the exact order sentence is identical. It does not touch coordinates. Under the restriction that this order is the only relevant difference, this collapses all sixteen to the earlier eight, including exactly the same decoder outputs where the text and input IDs agree. This guarantees the same 98% achieved on the earlier eight. The dictionary would be unsafe if the sentence omitted a material difference. The scope is one wrapper and one hand-written alternative wording.

## First three agents

[CPU 7888981](../results/program/1089/three.json). With original headings OLMo 3 7B, Granite 8B and Phi-4 score 98%, 99.5% and 23% on all sixteen. Removing both identifiers gives 97%, 99.5% and 96%. The mean changes from 73.50 to 97.50, principally due to Phi-4. An exact dictionary scores 99.33, the original score on the familiar eight. The rewritten order sentence with and without identifiers gives 33.33 and 80.83. Keeping just the identifiers fails every group for every model. These initial observations use the same single alternate wording in both roles.

## Seven models, first histories

[Primary report](../results/program/1089/primary.json) 7890751. Seven fixed learners after independent weighting. Each cell is the fraction of 200 regions for which every required image matches the client. An identifier includes the version and the system of reference.

| Heading | Earlier eight | All sixteen |
|---|---:|---:|
| Intact | 99.29 | 68.43 |
| Remove earlier identifier | 87.71 | 84.93 |
| Remove current identifier | 97.00 | 95.29 |
| Remove identifier for C only | 99.29 | 91.29 |
| Remove both | 97.93 | 97.93 |
| Keep identifiers alone | 0 | 0 |
| One paraphrase, with identifiers | 71.07 | 37.29 |
| Same paraphrase, without | 79.93 | 79.93 |
| One dictionary keyed by the order sentence | 99.29 | 99.29 |

Removing both identifiers **gains 29.50 [27.57, 31.43]** points on all sixteen and costs 1.36 on the original eight. Gains by model in the standard order are −1, 0, +3.5, +63, +73, +67.5 and +0.5. The caller still supplies the true client version and handles the request parameters. With one other wording of the order instructions, removing both improves over leaving both by 42.64 [39.93, 45.36], yet it scores 18.00 points lower than using the practiced order text alone. When only identifiers are present, 98.20% of the B/C calls yield the other region. Profile names are inadequate for these particular learners even though the service definitions determine the result. All intervals resample the same map pairs across the seven fitted models.
