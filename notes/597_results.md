# One learned call per household instruction

20 December 2026 • [Plan](597_pre.md) · [How the library was built](594_results.md) · [Pairing](../src/course597.py) · [Training](../src/fit598.py) · [Prediction](../src/ask599.py) · [Execution](../src/execute602.py) · [Scoring](../src/score603.py)

**What this establishes.** Translating requests to named procedures is viable with small instruction models. A large part of the template-to-human drop persists even after correcting the output format. So far the most successful reference here uses a *fixed* library. Adding relevant-looking examples to the prompt does not consistently improve it. The skill manifests were extracted from authored demonstration commands, and training pairs each accepted template episode with one real human description of the same game. This is supervised transfer with an additional language label. It does not demonstrate learning directly from the natural-language episode.

The library contains six sequences and the interpreter uses authored object navigation. The primary locator uses the same search preferences as the fixed policy. Generating the call costs one model request. Every search or manipulation command counts against the 50-command budget. Invalid calls immediately fail. The open decoder reads a single line. All outcomes below use the same 120 training-source games across renderings. Each alternative can repeat a task, so the denominator is never multiplied by the number of descriptions.

## OLMo 2 1B

The [sealed curriculum](../results/program/597/verified.json), [model](../results/program/598/olmo1/7848943/verified.json), [primary results](../results/program/603/olmo1/7848943/0/native/total.csv), [room-paired intervals](../results/program/603/olmo1/7848943/0/native/effects.csv), [second](../results/program/603/olmo1/7848943/1/native/total.csv) and [third human instructions](../results/program/603/olmo1/7848943/2/native/total.csv), and [templates](../results/program/603/olmo1/7848943/T/native/total.csv) document the following counts. All simulator traces were sealed and replayed in a separate CPU job.

| Training condition | Valid primary calls | Correct triple | Primary wins | With three examples | Wins by 15 | Second wording | Third wording | Template wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B, initial model | 0 | 0 | 0 | 23 | 0 | 0 | 1 | 2 |
| W, 118 human pairs | 111 | 60 | 60 | 60 | 52 | 61 | 64 | 91 |
| D, W plus 563 more human pairs | 119 | 89 | 88 | 85 | 74 | 89 | 84 | 107 |
| T, same games as D with templates | 28 | 20 | 19 | 24 | 17 | 16 | 17 | 115 |
| U, W plus 176 paired calls from uniform practice | 115 | 85 | 85 | 77 | 72 | 82 | 79 | 100 |
| G, W plus 182 paired calls from selective practice | 118 | 75 | 76 | 69 | 64 | 78 | 76 | 91 |

The “with three examples” column uses the primary instructions and a 96-entry store. The other columns use no retrieved text. Copying one nearest call from the D store solved 16 and from W solved 20. The original authored hand parser solved seven human goals. Substituting the location memory from the warm demonstrations for the hand preferences led to 90 D wins, an increase of 1.67 points [−1.6, 4.9]. Over the 120 primary games D used 59,210 prompt tokens, 1,077 decoded tokens and 1,504 commands, including 12 invalid ones. Retrieval raised the prompt cost to 67,716 tokens.

Relative to W, D gains 23.33 points in success [13.0, 34.6]. Relative to T the increase is 57.50 points [46.6, 69.5]. U trails D by 2.50 [−8.0, 11.7] and leads G by 7.50 [0.7, 14.6]. These are paired 95% intervals from 10,000 room resamples conditional on the training runs. The effect of adding three examples to D is −2.50 [−10.1, 5.6]. The U and G histories are different populations and have fewer usable games with more repeated practice. The same unseen source is used for all evaluations, and selection was never conditioned on those outcomes.

Of the 115 primary utterances absent from the D curriculum, 84 led to wins for D. Only 21 games also have a goal triple absent from that curriculum, of which 14 succeeded. This was substantially a **new wording** test. Three correctly interpreted D calls did not reach reward. Two others reached reward with a different triple. The distinction motivates [the alternative routine test](612_pre.md).

### Syntax control

All 69,984 canonical calls fit in 17 tokens including termination on both tokenizers. The [grammar control](605_pre.md) gives every procedure both full arguments. It uses no semantic constraints. For 1B, [guaranteed syntax](../results/program/605/measure/olmo1/7848943/0/parse/total.csv) changes the no-retrieval human interpretation counts from 89 to 90 for D and 20 to 48 for T. Among T's 28 originally valid outputs none changes after the constraint. It rescues 28 of the 92 invalid responses. See [paired changes](../results/program/610/olmo1/7848943/parse/changes.csv).

The D minus T advantage in triple agreement on primary human wording falls from +57.5 to +35.0 points [24.0, 47.0]. D is 7.5 points behind T on the templates under either decoder. This puts the interaction between training language and evaluation wording at +42.5 [30.8, 53.6] with guaranteed syntax. Imposing syntax reduces that interaction by 22.5 points [15.2, 30.6]. D has 114 correct routines, 112 correct items and 100 correct destinations, versus 101, 102 and 66 for T. Some assignments have more than one error. [Full contrast estimates](../results/program/610/olmo1/7848943/parse/effects.csv). The interpretation counts score fields inferred from the task template. They should not be presented as simulator wins.

On the simulator the [1B paired comparison](../results/program/610/olmo1/7848943/native/effects.csv) yields 89 versus 46 with syntax enforced. The human advantage is +35.83 points [24.59, 47.71], down 21.67 points from the unrestricted comparison. Of T's 28 interpretation corrections, the net number of additional wins is 27. On the template the 1B D policy trails T by 6.67 points [−12.50, −1.85]. An apparent effect of how the model learned to ground language can partly reflect its ability to obey the output format.

## OLMo 2 7B

[Main outcomes](../results/program/603/olmo7/7848953/0/native/total.csv) · [Paired contrasts](../results/program/603/olmo7/7848953/0/native/effects.csv) · [Template outcomes](../results/program/603/olmo7/7848953/T/native/total.csv) · [Grammar diagnostics](../results/program/610/olmo7/7848953/parse/changes.csv)

| Prior practice | Well formed on human | Agrees on human | Wins on human | With three examples | Change in wins | Wins on template |
|---|---:|---:|---:|---:|---:|---:|
| Base | 12 | 3 | 2 | 23 | +21 | 5 |
| W | 116 | 83 | 80 | 76 | −4 | 107 |
| D | 119 | 96 | 94 | 83 | −11 | 104 |
| T | 55 | 35 | 34 | 53 | +19 | 115 |
| U | 119 | 90 | 89 | 85 | −4 | 108 |
| G | 119 | 89 | 87 | 91 | +4 | 109 |

Each entry counts games out of 120. The table uses open decoding and the authored search policy. D improves on W by 11.67 points [2.8, 22.6] and on T by 50.0 points [38.9, 62.0]. Only 2 more wins separate U from G [−2.2, 6.0 points]. Adding three examples to D costs 9.17 points [−17.6, −1.9] while T gains 15.83 [9.5, 23.4]. The difference of these changes is −25.0 points [−35.8, −15.9]. At 1B this interaction is smaller at −6.67 points [−14.8, 1.8].

The 7B diagnostic with guaranteed syntax changes D's agreement from 96 to 96 and T's from 35 to 62. Adding examples under that decoder gives 88 and 70 respectively. **The memory contents differ by learner.** Each retrieves three examples in its own training language, so both the selected games and the text shown can differ. For an intervention on the reader only we need to cross each trained model with exactly the same external memory. Separate retrieval as a source of examples from its use for spatial search.

### Further checks at 7B

The human-trained reader D wins 94, 84 and 91 games under free generation for the three human renderings, while template-trained T wins 34, 32 and 32 in that free-form comparison. Three examples drawn from each reader's own practice change these free-generation scores to 83, 74 and 76 for D and 53, 51 and 50 for T. Only the first rendering is the primary outcome. The three totals come from the same 120 games.

On the primary request, explicitly enforcing call syntax yields 94 versus 60 without memory. The gap is 28.33 points [18.25, 39.47]. Three examples from each reader's own memory now yield 87 versus 67. The change in the gap is −11.67 points [−22.50, −2.46]. The [next test](620_results.md) supplies the very same examples to both readers and trains new models that practice in the presence of retrieval. The [direct control](607_results.md) shows how extra primitive training changes the accuracy comparison.
