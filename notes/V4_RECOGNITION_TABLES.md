# Development contrasts by task and model

Generated from the released [aggregate files](../results/v4/recognition-2/). See the [study record](V4_RECOGNITION_D0.md) for scope and interpretation. All accuracies are percentages. Differences are percentage points with 90% paired question intervals where shown. These estimates are exploratory.

## Do the signs from the tie experiment transfer?

The gap is accuracy when the correct solution appears first minus accuracy when it appears second. The same question contributes both orders. Ordinary labels are 1 then 2. Reversed labels are 2 then 1. The quantitative prediction uses the observed ordinary gap and the ratio of the two signed preferences on historical MATH ties. Only the three larger collectors had predictions.

### GenSelect

| Collector | Ordinary gap | Reversed gap | Predicted reversed gap | Accepted first, ordinary (%) | Accepted first, reversed (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mistral Small 24B | +82.4 [79.5, 85.2] | +93.9 [92.0, 95.7] | +43.9 | 88.1 | 96.3 |
| Qwen3-14B | −27.3 [−31.6, −22.9] | +99.4 [98.8, 99.8] | −7.1 | 39.5 | 99.8 |
| OLMo 3.1 32B | +44.1 [39.6, 48.6] | +2.1 [−3.1, 7.2] | −42.7 | 68.2 | 51.4 |
| Qwen3-8B | +27.1 [22.6, 31.6] | +22.2 [16.4, 27.9] | — | 60.8 | 62.1 |
| OLMo 3 7B | +9.4 [4.1, 14.5] | +98.8 [98.0, 99.6] | — | 53.9 | 99.4 |

| Readout | Signs correct | Order correct | Scaled MAE | Unchanged MAE | Negated MAE | Zero MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete choice | 4/6 | No | 67.1 | 60.1 | 98.2 | 65.2 |
| Legal first token | 5/6 | No | 67.2 | 62.6 | 97.2 | 65.2 |
| Unrestricted top token | 5/6 | No | 65.3 | 62.5 | 97.3 | 65.9 |

MAE averages absolute prediction errors in points over three collectors. The predeclared ordering is Mistral > Qwen > OLMo under reversed numbering. An unrestricted top token outside the two legal responses fails. The next table shows how often this happens across all four views, and how each readout behaves on reversed numbering.

| Model | Invalid top token (%) | Legal first-token gap | Unrestricted top-token gap |
| --- | ---: | ---: | ---: |
| Mistral Small 24B | 0.00 | +95.1 [93.6, 96.6] | +93.4 [91.4, 95.3] |
| Qwen3-14B | 0.00 | +99.4 [98.8, 99.8] | +99.4 [98.8, 99.8] |
| OLMo 3.1 32B | 0.00 | −1.1 [−6.2, 4.0] | −4.9 [−10.2, 0.4] |
| Qwen3-8B | 0.00 | +14.6 [9.0, 20.4] | +4.5 [−1.6, 10.5] |
| OLMo 3 7B | 0.05 | +98.8 [98.0, 99.5] | +98.4 [97.5, 99.2] |

### APPS

| Collector | Ordinary gap | Reversed gap | Predicted reversed gap | Accepted first, ordinary (%) | Accepted first, reversed (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mistral Small 24B | +34.9 [29.7, 40.1] | +40.1 [33.8, 46.5] | +18.6 | 61.7 | 64.4 |
| Qwen3-14B | −17.7 [−22.7, −12.6] | +96.7 [94.8, 98.5] | −4.6 | 44.5 | 96.8 |
| OLMo 3.1 32B | 0.0 [−5.2, 4.8] | +82.5 [78.4, 86.2] | 0.0 | 50.0 | 86.8 |

| Readout | Signs correct | Order correct | Scaled MAE | Unchanged MAE | Negated MAE | Zero MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete choice | 3/6 | No | 68.4 | 67.3 | 78.9 | 73.1 |
| Legal first token | 4/6 | No | 71.3 | 70.2 | 80.1 | 75.2 |
| Unrestricted top token | 4/6 | No | 68.4 | 64.8 | 79.9 | 72.4 |

MAE averages absolute prediction errors in points over three collectors. The predeclared ordering is Mistral > Qwen > OLMo under reversed numbering. An unrestricted top token outside the two legal responses fails. The next table shows how often this happens across all four views, and how each readout behaves on reversed numbering.

| Model | Invalid top token (%) | Legal first-token gap | Unrestricted top-token gap |
| --- | ---: | ---: | ---: |
| Mistral Small 24B | 0.00 | +45.9 [40.0, 51.7] | +39.0 [32.3, 45.4] |
| Qwen3-14B | 0.00 | +96.7 [94.8, 98.5] | +96.7 [94.8, 98.5] |
| OLMo 3.1 32B | 0.00 | +82.9 [78.8, 86.6] | +81.4 [77.0, 85.5] |

## Where can code selection fail?

APPS single-success pairs have one program passing the full test suite. The two subsets may overlap. The first two execution checks and the full suite were run separately. The prompts contain the statement and signature, with no external test results.

| Collector and subset | n | Ordinary accuracy | Ordinary gap | Reversed gap | Pooled accuracy, two orders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mistral Small 24B, one passes | 269 | 74.7 | +34.9 [29.7, 40.1] | +40.1 [33.8, 46.5] | 84.8 |
| Mistral Small 24B, both pass first two checks | 70 | 72.1 | +50.0 [40.0, 60.0] | +54.3 [42.9, 65.7] | 81.4 |
| Mistral Small 24B, both run without error | 189 | 75.4 | +35.4 [29.1, 41.8] | +37.0 [29.6, 44.4] | 84.1 |
| Qwen3-14B, one passes | 269 | 80.4 | −17.7 [−22.7, −12.6] | +96.7 [94.8, 98.5] | 89.6 |
| Qwen3-14B, both pass first two checks | 70 | 76.8 | −9.3 [−20.0, 1.4] | +94.3 [90.0, 98.6] | 85.7 |
| Qwen3-14B, both run without error | 189 | 79.1 | −20.6 [−27.0, −14.6] | +96.8 [94.7, 98.9] | 87.8 |
| OLMo 3.1 32B, one passes | 269 | 79.9 | 0.0 [−5.2, 4.8] | +82.5 [78.4, 86.2] | 84.4 |
| OLMo 3.1 32B, both pass first two checks | 70 | 76.4 | +7.1 [−2.9, 17.1] | +88.6 [81.4, 94.3] | 81.4 |
| OLMo 3.1 32B, both run without error | 189 | 78.6 | +3.7 [−2.1, 9.5] | +84.7 [79.9, 88.9] | 83.6 |

## Can a single comparison be calibrated?

All offsets use the historical MATH collectors, except the two-fold in-domain reference. The two matched samples have the same number of comparisons. Identifying ties also requires verification. The table reports the unadjusted accuracy, two paired contrasts, and the accuracy after pooling the two orders or all four displays. Calibration intervals are conditional on the fitted offsets.

### GenSelect single successes

| Model | Ordinary | Tie offset | Gain | Tie minus ungraded | In-domain | Two views | Four views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mistral Small 24B | 54.1 | 52.8 | −1.3 [−3.0, 0.5] | −2.4 [−4.4, −0.5] | 56.1 | 58.0 | 58.8 |
| Qwen3-14B | 65.2 | 52.1 | −13.2 [−15.6, −10.7] | −5.4 [−6.9, −3.9] | 66.1 | 69.4 | 68.8 |
| OLMo 3.1 32B | 60.5 | 51.6 | −9.0 [−11.3, −6.6] | −4.6 [−6.2, −3.0] | 62.3 | 66.8 | 65.2 |

### APPS single successes

| Model | Ordinary | Tie offset | Gain | Tie minus ungraded | In-domain | Two views | Four views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mistral Small 24B | 74.7 | 54.5 | −20.3 [−23.4, −17.1] | −6.3 [−8.2, −4.5] | 77.3 | 84.8 | 85.1 |
| Qwen3-14B | 80.4 | 62.6 | −17.8 [−20.6, −14.9] | −9.3 [−11.5, −7.1] | 83.8 | 89.6 | 91.4 |
| OLMo 3.1 32B | 79.9 | 51.1 | −28.8 [−32.0, −25.7] | −2.4 [−3.5, −1.3] | 79.2 | 84.4 | 85.9 |

### All 738 APPS pairs

| Model | Ordinary | Tie offset | Gain | Tie minus ungraded | In-domain | Two views | Four views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mistral Small 24B | 47.8 | 40.4 | −7.4 [−8.7, −6.2] | −2.3 [−3.0, −1.6] | 48.8 | 51.5 | 51.6 |
| Qwen3-14B | 49.9 | 43.4 | −6.5 [−7.6, −5.3] | −3.4 [−4.3, −2.6] | 51.2 | 53.3 | 53.9 |
| OLMo 3.1 32B | 49.7 | 39.2 | −10.5 [−11.9, −9.1] | −0.9 [−1.4, −0.5] | 49.5 | 51.4 | 51.9 |

On those same 738 problems Granite passes 169/738 (22.9%), Phi-4 passes 404/738 (54.7%) and a perfect selector could pass 421/738 (57.0%). These rates condition on the filtered pair set.

[Signed forecasts](../prereg/v4_recognition_transfer.md) · [APPS transfer](../prereg/v4_recognition_apps_transfer.md) · [Offset specification](../prereg/v4_recognition_offset.md) · [Generator](../jobs/v4_recognition_tables.py)
