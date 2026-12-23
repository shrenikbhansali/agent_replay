# Untrained instruction models on documentation alone

[Design](1072_pre.md) · [executable tasks](1071_pilot.md) · [all seven](../results/program/1072/seven.json) 7886589. Earlier reports 7886380, 7886391 and 7886480 use overlapping fits.

## Selection after one attempt per request

Each agent receives the same 1,024 requests, one specific prompt per request and one trial. Of these attempts 526 have matching earlier and current conventions (51.37%). A correct answer must specify the exact parameters and return the correct output. The final column counts pairs of different successes with two current documentation strings and unchanged fields from the two equivalent earlier exports. Such a pair permits the exchange without any appearance of new targets or exposure to additional inputs with positive credit.

| Agent | Valid | Approved | Agreement excess, points | Two approved | Eligible pairs |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 867 | 552 | +34.50 | 155 | 112 |
| Granite 8B | 680 | 406 | +45.68 | 86 | 81 |
| OLMo 2 7B | 0 | 0 | undefined | 0 | 0 |
| OLMo 2 13B | 877 | 606 | +18.27 | 218 | 101 |
| Phi-4 14B | 0 | 0 | undefined | 0 | 0 |
| Mistral Small 24B | 0 | 0 | undefined | 0 | 0 |
| OLMo 3.1 32B | 1,024 | 835 | +11.63 | 360 | 136 |

**The prespecified equal-model selection statistic is undefined** because three agents never satisfy the strict response format. The other four average +27.52. On Window alone the corresponding numbers are +46.59, +46.10, +46.00 and +30.17. On Swatch, OLMo 3.1 32B succeeds on every practice call, so filtering has no effect. The other models' zeroes are a signal about the wrapper under these instructions. The [format audit](1076_pilot.md) and [new prefix condition](1078_pre.md) separate this issue from the substantive task.

## Limits of a direct comparison

On the first wording, the seven stock agents succeed on all eight required outputs for 9.14% of Window/Swatch pairs and 0.07% of Daily/UTC pairs. Hiding both descriptions and retrying after rejection leaves these two scores unchanged. One-time direct selection of a conversion using 16 inspection questions and a literal edit recognizer yields 7.14% and 0.00% respectively. It tends to select a change even for equivalent conventions. **This poor converter is an inadequate comparison**. The [decomposed documentation baseline](1075_pre.md) tests the two descriptions separately. An exact supplied conversion with the same literal parser yields 100% by design. If we require the actual stock agent to supply the edit and preserve invalid responses, the corresponding known-object replacement gets 39.64% and 20.14%. Results on withheld operations and rewordings matter to the scientific claim.
