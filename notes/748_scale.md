# A larger model also learns a preferred display

21 December 2026, 00:04 UTC · [Enrollment](745_pre.md) · [Main study](748_replication.md) · [Second family](748_family.md) · [13B effects](../results/program/748/olmo13/1_AO/effects.csv) · [Independent reconstruction](../results/program/766/olmo13/1/means.csv) · [Invalid-call check](../results/program/792/olmo13/748/1_AO/effects.csv)

The full complementary assignment study on the same additional requests is complete. OLMo 2 13B Instruct, seed 17745, produced 32,732 responses. The main evaluation uses the 833 requests for the 36 paired tools. The rows below refer to the two **different** experiments. Each estimate averages both orientations and the three independently prescribed assignments, then all 36 APIs equally. Accuracy is in percent and differences are in points. Confidence intervals resample 18 API pairs, holding the fits fixed.

| Display change | Matched | Conflicting | Balanced | Difference [95% interval] | Positive pairs |
|---|---:|---:|---:|---:|---:|
| Remove list | 54.94 | 26.66 | 52.04 | 28.28 [20.58, 36.32] | 17 / 18 |
| Reverse order | 57.08 | 42.98 | 55.63 | 14.10 [8.14, 20.52] | 17 / 18 |

On the 176 requests with nonempty calls that did not appear in teaching, the differences are 19.18 and 10.87 points respectively. Of the 36 tools, 25 show a positive order effect. Excluding each tool in turn gives 12.22 to 14.76 points. On 99.58% of the weighted comparisons all four calls are valid. Those comparisons contribute 14.10 of 14.10 points. The full access advantage exceeds the order advantage by 14.18 [7.62, 21.18].

## Format and truncation across 50 tools

Counts pool all 1,169 additional requests, both views, the six complementary policies and a balanced control. Each 7B OLMo row also pools its three adapter seeds. An output reaching the length cap without an end marker fails the parser. These counts include unpaired and newly trained tools.

| Model | Outputs per intervention | Invalid access | Invalid order | Truncated access | Truncated order |
|---|---:|---:|---:|---:|---:|
| OLMo 2 1B | 16,366 | 176 | 66 | 0 | 24 |
| OLMo 2 7B | 49,098 | 121 | 116 | 0 | 0 |
| OLMo 2 13B | 16,366 | 53 | 24 | 0 | 0 |
| Zephyr 7B beta | 16,366 | 20 | 14 | 0 | 0 |

These are model checks on a shared population. They give limited evidence about scale because the number of training seeds differs and architecture, data, pretraining and tokenizer can vary. The paired tool assignment is an analysis device. A deployment policy would need to resolve the request without its label.
