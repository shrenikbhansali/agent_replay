# A single strong collector with many duplicate approvals

[Plan](1102_pre.md) · [selection](../src/expert1102.py) · [checks](../src/report1102.py) · [Granite](../results/program/1102/mapopen.json) 7890775 · [three models](../results/program/1102/mapthree.json) 7890854. Development. In the WMS log, OLMo 3.1 32B makes 1,010 strong successes out of 1,024 calls. Each policy selects one success for every observed request and current client combination. Every selection includes the same 510 responses. The raw selected texts are identical between policies. A common serializer changes the spelling of a number for one of those 510 in all policies. Of 246 requests with all four responses correct, 244 with four canonical answers permit the controlled switch. On these 244 each previous client, current client, old call and target appears equally often across training runs. Context pairings outside these requests are identical.

| Credited pair | Familiar eight | All sixteen | Individual agreements | Individual conflicts | Opposite map on conflicts | Valid |
|---|---:|---:|---:|---:|---:|---:|
| Match | 70.83 | 60.67 | 100 | 87.71 | 0.58 | 95.73 |
| Cross | 98.50 | 71.50 | 99.54 | 99.88 | 0 | 99.94 |
| Mix | 97.83 | 86.00 | 99.96 | 99.29 | 0 | 99.77 |

Mix improves over the mean of the endpoints on familiar maps by **13.17 [11.00, 15.42]**, short of the planned 15 points. Gains are 16.5, 0.5 and 22.5 on Granite 8B, Phi-4 and OLMo 2 13B. Compared to Cross alone the average change is −0.67 [−2.17, 0.83] on eight versus +14.50 on all sixteen. The change in opposite maps between Match and Cross is just 0.58 points. This is a large difference in joint execution without prominent literal coordinate copying. The intervals use 200 paired geographic units and retain the same three trained learners. The comparison is causal for those logs. It does not tell us which version pairs arise in a deployment or whether a programmer should deduplicate.

## Colors from a teacher with one failure in 2,048 attempts

[Same three learners](../results/program/1102/colorthree.json) 7891743. OLMo 3.1 32B supplies 1,024 canonical responses over 512 requests for Swatch. All four attempts are literal successes on 511, and the remaining request uses the same successful agreeing pair in every policy. All runs use the supplied operation stem and decode the arguments.

| Policy | Copy channels | Individual correct | All eight | Individual correct with changed wording | All eight with changed wording |
|---|---:|---:|---:|---:|---:|
| Match | 100.00 | 50.00 | 0.00 | 50.00 | 0.00 |
| Cross | 18.62 | 68.63 | 33.67 | 66.29 | 31.33 |
| Mix | 50.00 | 100.00 | 100.00 | 53.58 | 5.67 |

The teacher almost never fails. Every answer taught can be identical, yet Match causes unconditional copying on all three learners. Mix gives every image correctly across the eight familiar presentations in every one of the 100 groups, **83.17 [82.83, 83.33] points over the mean endpoint**. Cross scores 1, 100 and 0% respectively on the same measure. Under rewording Mix falls to 5.67%, ten points below the mean endpoint. The contrast illustrates a failure of robustness despite apparently perfect learning. A different intervention [1100](1100_pilot.md) fixes even the semantic conversions while varying pairings of descriptions.
