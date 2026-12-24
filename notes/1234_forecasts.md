# Committed forecasts for new solver pairs

[Plan](1234_pre.md) · [Numeric commitments](../results/program/1234/forecasts.json) · [Independent replay](../results/program/1234/verified.json)

Before any Gemma-pair evaluation, jobs 7948578 and 7948596 reconstructed and verified the following predictions. Artifact SHA-256 `297682ffd44e0ae98d73edcc9ee0390c29f856af25c56a383b7617966123bec8`. The data file also locks the two secondary orderings and the comparison forecasts.

H is half of the change in First-minus-Last accuracy when Gemma moves from last to first for every request. The forecast is the difference in solvers' unedited success rates multiplied by the student-specific priority effect measured on **the other benchmark**, using the previous OLMo / Qwen proposals. Both display orders will be scored for every question. All differences below are in percentage points.

| Evaluation | Gemma paired with | Solved only by Gemma / partner | Solver gap | Predicted H, OLMo | Predicted H, Qwen |
|---|---|---:|---:|---:|---:|
| Spider | Qwen | 105 / 105 | 0.00 | 0.00 | 0.00 |
| Spider | OLMo | 273 / 64 | 20.21 | 9.53 | 4.33 |
| BIRD | Qwen | 251 / 137 | 7.43 | 3.01 | 1.71 |
| BIRD | OLMo | 523 / 51 | 30.77 | 12.46 | 7.06 |

For Gemma / Qwen on Spider, 210 distinct questions admit a switch despite an exactly zero prediction in aggregate. The accompanying prediction is that both readers still show a positive effect on these 210 problems. We selected this test because the aggregate solver scores match. We did not select it based on how the students respond to those two drafts together.

No individual reader responses to Gemma paired with one of the original proposals have been used to generate any of these numbers. The historical effects, proposal sets and known solver scores all come from this campaign.
