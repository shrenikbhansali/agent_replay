# Which decision decides the error?

This supplement checks the main program experiment in **One Token of Training Credit**. It uses anonymous histograms and small authored examples. No GPU, API calls, model weights, generated research programs, or dataset downloads are needed. Use Python 3.10 or later with NumPy. Run inside the extracted archive with assertions enabled.

~~~bash
python3 audit_writer.py
python3 audit_writer.py --prompts
~~~

The second command also prints the aided and solo prompt formats exactly as rendered on the examples. The assisted Python instruction asks the writer to review two candidates and explicitly permits a corrected solution. The solo instruction is different. The primary causal comparisons keep the prompt distribution fixed across paired training histories.

## What is checked?

1. **Inputs and masks.** The script runs three small authored SQL examples on an in-memory SQLite table and three fixed, authored Python programs on two inputs each. Only the literal examples in `examples.py` are executed. Each task has two passing programs and one near miss. It runs the archived mask construction on actual token sequences for those examples, checks each cell against an independent allocation rule and checks that the two presentations have the same combined weight at every target token. It also tests an EOS difference, a single winner and a damaged mask.
2. **Paired errors.** The counts in `aggregates.json` are frequency tables. For each policy, family and seed, each row gives a frequency, six grade bits in the order FIRST alone, FIRST passing-first, FIRST passing-last, LAST alone, LAST passing-first, LAST passing-last, and two exact failing-copy bits. The checker derives both event directions, without assuming equality of the two solo programs. It counts 1,034 events and no mirrors among 5,742 opportunities for first-difference supervision. Of these 998 copy both failing proposals exactly. The NEXT control has two events and one mirror. Separate histograms count the number of events per problem in each family across three fits. They give 456 of 957 problems at least once, 101 in both families and ten in all six comparisons.
3. **Factorial intervals.** Per-seed counts for unaided, passing-first and passing-last outputs determine each gap. Holding the later assignment fixed, changing only the first assignment changes this signed gap by 73.5 to 150.9 percentage points. Holding the first fixed, the largest absolute shift from changing the rest is 15.8 points. These are differences of signed gaps. For each contrast separately a histogram records how many clusters share a given size and three summed changes, in seed order. No question, database or cluster identifier is included. The verifier agrees on all seed estimates derived both ways, then performs a fresh 20,000-draw paired bootstrap. It resamples problem clusters and fit indices independently with replacement. Merging identical clusters with frequency weights preserves their sampling probabilities. The second set of intervals uses the same 24-comparison adjustment as the recorded interval endpoints, with a different random stream. The script prints both sets and their largest discrepancy. Tail endpoints have Monte Carlo error.

## Optional local tokenizer check

The package contains no tokenizer files. If the two pinned tokenizers are available in local folders `qwen3` and `o37`, use a compatible version of Transformers and pass their common parent.

~~~bash
python3 audit_writer.py --models /path/to/local/tokenizers
~~~

The script uses local files only. The model names and immutable revisions are under `examples` in `aggregates.json`. It checks both programs through EOS and the digest of chat-template tokens for each example, with optional Qwen thinking disabled. Without this flag it uses the fixture tokens stored in the archive. The recorded inputs are separate encodings of messages and completions. `production.py` contains the original prompt builders and core training functions. In the fit function the design object must be provided explicitly. Running full LoRA fits additionally needs Torch, PEFT, model weights, a training bank and the task-specific design object.

## Limits

These checks can detect a mask error, an aggregation error or inconsistent results across the independent counts. The reported statistics are conditional on the original execution records. This package does not establish the correctness of those underlying grades, the quality of generated programs, or the frequency of this behavior outside the measured conflicts. The toy executions illustrate the design. Full-scale regrading requires separate isolated execution with the actual benchmark tests. Do not run arbitrary generated Python in this process.
