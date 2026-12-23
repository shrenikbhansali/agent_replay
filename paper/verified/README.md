# Identical Answers, Different Mistakes

[Read the paper](verified.pdf) · [Decision record](../../CX_DIRECTION.md) · [Study timeline](../../CAMPAIGN_2.md) · [Literature notes](../../notes/CX_RELATED.md)

This is a separate ACL working paper on what a model learns from the contexts of correct tool calls. The earlier [replay paper](../replay/replay.pdf) is unchanged. These are development experiments. They use existing evaluation panels repeatedly, and several comparisons were motivated by earlier results. A checked run has passed the declared computational checks. That status does not turn an exploratory analysis into an independent confirmation.

## Try the evidence offline

[Open the viewer](reader/explore.html) · [Download the four files](reader.zip) · [Array guide](reader/README.md)

Compare any of 33,600 map calls, inspect the 229 Granite interventions, interchange optimizer states, trace an effect through a second log of successful answers and vary the cost of a wrong dialogue call. Unpack the ZIP and run `python3 reader/verify.py` with NumPy to reconstruct selected paired intervals and training design checks. This works away from the cluster without external requests. The extraction and validation steps are in [Study 1152](../../notes/1152_pilot.md). In this directory `python3 -B pack.py --check` verifies the generated viewer, checks the four archived files against their local copies and runs the checker from a temporary directory. The study files are internal development material.

## Read the evidence

| Question | Design | Results and checks |
|---|---|---|
| What is an actual wrong image? | [Native WMS](../../notes/1065_pre.md), [paired regions](../../notes/1066_pre.md) | [Three native PNGs and parameters](figures/native/evidence.json), [figure generator](maps.py) |
| Can a single teacher produce both histories? | [Independent reconstruction](../../notes/1106_pre.md) | [Support on the original prompts](../../notes/1106_pilot.md) |
| Could one example matter? | [Every available exchange](../../notes/1107_pre.md), [forecast lock](../../notes/1108_pre.md) | [Coverage and numerical checks](../../notes/1107_pilot.md), [prospective forecasts](../../notes/1108_pilot.md), [reshuffling](../../notes/1127_pilot.md) |
| Can the difference persist at identical weights? | [Optimizer intervention](../../notes/1119_pre.md) | [Moments](../../notes/1119_pilot.md), [restart](../../notes/1122_pilot.md), [next successes](../../notes/1118_pilot.md) |
| Could a likelihood filter create the effect? | [Paired choice](../../notes/1111_pre.md) | [Paired](../../notes/1111_pilot.md), [independent](../../notes/1113_pilot.md) |
| Does one turn affect a different service? | [Dialogue sample](../../notes/942_pre.md), [determinism](../../notes/1123_check.md) | [Banking](../../notes/1123_pilot.md), [optimizer](../../notes/1124_pilot.md), [services](../../notes/1133_pilot.md) |
| Do the meanings need to change? | [Sentence order](../../notes/1121_pre.md), [four input fields](../../notes/1138_pre.md) | [Wording](../../notes/1121_pilot.md), [matched triples](../../notes/1138_pilot.md) |
| Do students make the teacher's errors? | [Two teachers](../../notes/1128_pre.md) | [Paired](../../notes/1128_pilot.md), [geographic reassignment](../../notes/1136_pilot.md), [path between teachers](../../notes/1137_pilot.md), [all successes and single attempts](../../notes/1139_pilot.md) |
| Can a second learner inherit this preference? | [Collection](../../notes/1141_pre.md), [directed pairs](../../notes/1142_pre.md) | [Reproduction of the intermediate learners](../../notes/1141_pilot.md), [one attempt](../../notes/1142_pilot.md), [all attempts](../../notes/1143_pre.md), [sentence edits](../../notes/1151_pre.md) |
| Does a caller change which agent performs best? | [Input conversion and sorting](../../notes/1145_pre.md), [voting](../../notes/1146_pre.md) | [Reversals](../../notes/1145_pilot.md), [tie-breaking](../../notes/1146_pilot.md) |
| Does the map result generalize? | [Different layer and geography](../../notes/1131_pre.md) | [Frozen checkpoints on rivers](../../notes/1131_pilot.md) |

## Rebuild in the shared research environment

Run from `research/paper/verified`. The first command checks the generated assets against the stored manifest and rebuilds the PDF. It does not call a model, submit a GPU job or access a remote service.

```bash
./make.sh --check
```

Use `./make.sh --tex` for prose changes with existing assets. Use `./make.sh` after deliberately updating the sources or generators. This replaces the generated tables, figure PDFs and [manifest](figures/data_hashes.json). Work in an independent directory for a reproduction that could overwrite another author's edits. The runner uses the local TinyTeX tree, ACL style, BibTeX, Python, NumPy, Matplotlib, pdfinfo and pdftotext. The template is set to preprint. Check the target venue's rules and replace the working author block before submission.

* [artifacts.py](artifacts.py) reads named reports under `results/program` and the model revision files. It builds the figures and tables with [dynamics](dynamics.py), [breadth](breadth.py), [changes](changes.py), [rivers](rivers.py), [teachers](teachers.py), [parity](parity.py), [caller interventions](callers.py) [intermediate logs](lineage.py), [initial gradient and locality probes](probes.py) and [prompt extraction](prompts.py). The figure and table entries are generated. The prose and its numerical statements are written individually. [claims.py](claims.py) matches selected estimates and confidence intervals to numbers in identified paragraphs. The [claim index](tables/claims.json) gives the report and field for each. This checks magnitude and decimal precision. Review direction, population, interpretation and uncatalogued quantities separately.
* [maps.py](maps.py) captures the three native MapServer images using a separate local environment and checks the bytes against existing transactions. The evidence file is written once. The ordinary paper build verifies the existing image files and their inputs. It never reruns collection.
* [audit.py](audit.py) checks hashes of the files in the manuscript manifest and the files pinned directly by its indexed reports, including the associated model artifacts. Use a CPU allocation for this larger read. From `research` the following command runs it without creating or overwriting a receipt.

```bash
sbatch --job-name=cx_verify_paper --time=01:00:00 jobs/torchbig.sh paper/verified/audit.py check
```

Avoid rebuilding the assets during an audit. [Stored evidence](evidence/) records the manifest hash at the time of each audit. A receipt for a previous revision is useful only with its original manifest. Hashes check byte identity, including agreement between registered summaries and their checks where both appear. They cannot establish scientific validity, independently verify every number in the text or account for the search over studies.

## Follow a result back to its job

From any linked study note, follow the report JSON to its `pins` and model entries. The trial folders contain `checked.json` and `summary.json`. A check names the GPU job, verifier job and hashes of the input record and summary. Go to the corresponding `runs/cx...` folder to find the training or inference record, configuration, generations and execution receipts. Some blocks store many runs and keep trainable-parameter digests instead of every adapter. The command pairs for an experimental batch are in `jobs/cxNNN.json`. Its submission receipts and output are in `logs/checkin1/cxNNN`. The linked protocol and worker take precedence over a historical planning note when determining what was executed.

Keep the per-question and per-batch controls when reproducing a fit. In particular, do not delete zero-weight presentations if the goal is byte-level reproducibility. Check the hardware and revision before comparing output digests. The two accelerator classes can generate different tokens from identical adapters. For dialogue, use the deterministic comparison and its own control for the single-turn effect. Every reanalysis using the same trained system shares its evidence.

## Data handling

The map tasks use local copies of public Natural Earth layers. The dialogue work uses allocated training dialogues and aligned versions of human schema annotations. The [dataset notes](../../notes/942_pre.md) document the source, adaptation and license. Preserve model and data licenses. No live business service is called. This directory is an internal build, with references to local data outside it. It is not an anonymous public release. Do not package raw dialogues, model weights, private paths, cluster logs or unused evaluation records for external distribution.

