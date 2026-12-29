# A Judge’s Option Labels Shape Arithmetic Errors Two Generations Later

[Corrected reading copy](calculation.pdf) · [Corrections](CORRECTIONS.md) · [Original anonymous review build](anonymous.pdf) · [Extended study record](record.pdf) · [Blind reviews](../../reviews/v4/VERSIONS.md) · [Research log](../../CAMPAIGN_V4.md)

Mistral Small judges two correct solutions. A teacher learns to write the numerical steps of the chosen one and teaches a student on different problems. The judge never returns. Neither learner sees its letters. Yet exchanging A and B changes which wrong answers a second generation computes. We test both OLMo teaching Qwen and Qwen teaching OLMo.

- On 247 GSM8K conflicts, Qwen's accuracy advantage for the correct calculation coming first changes from +56.3 to −26.9 points. With an independent shuffle for the final student, the same two histories give −0.7 and +4.6. The replies, examples and batches within each history are unchanged.
- Across three benchmarks and both teaching directions, the average absolute half-difference between order gaps falls from 28.5 to 1.3 points. The teaching data are rich in ties. The experiment establishes that the failure is possible. Its prevalence remains unknown. The same shuffle changes average conflict accuracy by −0.40 points, with individual changes from −3.50 to +3.51.
- The [collection design](../../prereg/v4_single_chain.md) allows each teacher to accept different replies. The [matched experiment](../../prereg/v4_two_generations.md) instead fixes the collection of replies at both stages. The [forecast study](../../prereg/v4_judge_forecast.md) uses four new judges on familiar problems and students.

The [paired public-data test](../../prereg/v4_pass_length.md) is a separate check on OpenMathReasoning GenSelect. Reversing successful solutions within training displays while keeping every reply fixed reduces the test gap by 23.3 and 30.2 points on full lists, with a much smaller change after removing all but one distractor. Mean accuracy over the two extreme displays falls by 4.4 and 3.6 points on full lists. This test changes display order, with no judge letters.

## Audit a collection

The [order audit](../../demo/calculation/JOINT.md) uses just the solver orders shown to the judge and the learner, the judge's lettering and the identity of the selected solution. From the repository root run `python3 demo/calculation/triple_audit.py --test`. The three examples have identical pair counts, yet the chosen solution can be first every time, last every time, or evenly split. A stronger empirical prediction about where independent shuffling would fall passed only ten of twelve tests.

## Reproduce the evidence

The corrected paper and extended account use one set of [exhibits and report digests](tables/manifest.json). The following archives reproduce analyses of numerical outcomes. They omit model weights, questions and raw generations. Independent audits of the underlying grading require those inputs.

| Archive | Instructions and scope |
| --- | --- |
| [relay.zip](relay.zip) | [One reply at each transition](../../demo/calculation/RELAY.md) |
| [chooser.zip](chooser.zip) | [One generation with a judge](../../demo/calculation/CHOOSER.md) |
| [sequences.zip](sequences.zip) | [Predictions, explanations, practice, matched teaching](../../demo/calculation/SEQUENCES.md) |
| [order.zip](order.zip) | [Change the student’s display](../../demo/calculation/ORDER.md) |
| [joint.zip](joint.zip) | [Pairwise balance and the collector audit](../../demo/calculation/JOINT.md) |
| [supplement.zip](supplement.zip) | [Token credit, numerical answers and teaching controls](../../demo/calculation/README.md) |
| [selection.zip](selection.zip) | [OpenMathReasoning GenSelect](../../demo/calculation/PUBLIC.md) |
| [width.zip](width.zip) | [Remove distractors from the same lists](../../demo/calculation/WIDTH.md) |

From this directory run `bash make.sh check` to verify the records, regenerate exhibits in memory, compare to tracked files and typeset the paper. Use `bash make.sh review` for the updated anonymous layout in `build/review/` and `bash make.sh record` for the extended version in `build/record/`. Use Python with NumPy and Matplotlib, the repository's TeX environment and ACL style files, and Poppler. See [make.sh](make.sh) for paths.

For the sensitivity to each new judge, run `python forecast_check.py sequences.zip out/forecast-new.json` after running `sequence_check.py --write out` in the extracted archive. This descriptive check drops each judge from scoring in turn while leaving all predictions fixed.

## Earlier working copies

[First](working/working.pdf) · [Second](letters/letters.pdf) · [Third](shuffles/shuffles.pdf) · [Fourth](generations/generations.pdf) · [Earlier program study](../branch/)

The four working copies were circulated before the final checks. None received a blind score. The earlier program study has its own [reviews](../../reviews/v4/branch/).
