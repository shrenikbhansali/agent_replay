# How Two Letters in a Judge’s Prompt Change a Student’s Arithmetic

[Read the working manuscript](letters.pdf) · 29 December 2026 · 8 main pages · 33 pages with references and appendices

This snapshot follows [When Correct Solutions Teach Different Mistakes](../working/working.pdf). Its opening result is new. Swapping the two answer labels on the judge’s screen changes the student’s mistakes even though the labels never appear in the student’s input. On some training problems the swap only exchanges which demonstration accompanies which order. The two-by-two experiment estimates this contribution separately from changes to the collection of demonstrations.

## How to read the evidence

- **Pages 1–4** report the first paired run. [Judge assignment](../../../prereg/v4_chooser.md), [letter intervention](../../../prereg/v4_judge_letters.md), [primary measurements](../../../results/v4/judge_letters/summary/), [single-display outcomes](../../../results/v4/chooser/results/), [single-display letter comparison](../../../results/v4/letter_forecast/reports/original_1.json). Mistral and OLMo were selected before collecting judgments. The letter intervention was specified after looking at these judgments. The [four-reply counts](../../../prereg/v4_letter_paths.md) were motivated by the first student results.
- **Pages 4–6** use the [previous working draft’s](../working/) three paired fits of the original one-token intervention. That study changes a loss weight directly. It tests sufficiency. It cannot establish that the entire effect of a judge operates through that token.
- **Page 6** distinguishes [three fits with identical verified teaching replies](../../../results/v4/checked_transfer/) from [one fit with one independently filtered demonstration per problem](../../../results/v4/logged_teacher/results/). The former fixes the teaching sets. The latter allows them to differ. Both cross OLMo and Qwen in both directions.
- **Page 7** gives a separate three-fit negative result for the recorded choice in [OpenMathReasoning](../../../results/v4/wild/). The first-token comparison does not rule out consequences of changing a whole reply.

Intervals on first fits describe question variation only. The prediction study on [four further judges](../../../prereg/v4_judge_forecast.md), [two rounds of teaching](../../../prereg/v4_two_generations.md) and [relabeled judgements on free prose](../../../prereg/v4_letter_explanations.md) are outside this snapshot. They are being evaluated separately.

This is an unscored progress draft. We reserve independent first-blind reviews for a later frozen manuscript. [Review protocol](../../../reviews/v4/VERSIONS.md).

## Rebuilding

In this directory run `bash make.sh verify`. The script checks the PDF for missing references, warnings, line overflow and main-text length. It uses the ACL style installed for the repository or the directory named by `ACL_DIR`, the shared bibliography in `paper/v4` and the fixed tables and figures in this folder. The checks do not retrain models. The dated snapshot stays separate from the manuscript under development one directory above it.
