# Removing distractors from public solution lists

Run `python width_check.py --write outcomes.json` after unpacking. Python 3.10+ and NumPy suffice. The program checks the files, recomputes both grading analyses, and prints point estimates and 98.75% intervals in percentage points. Every fit uses a different training seed.

Each NPZ covers one writer (OLMo 3 7B or Qwen3 8B). Binary arrays are indexed by fit, training display (recorded or passing solutions reversed in place), test list (full or reduced), placement of the unique passing solution (first or last), and problem. The same 256 problems appear throughout. Each reduction keeps the successful solution plus a single unsuccessful solution chosen by a fixed hash. The evaluations change both content and length. A positive effect means that reversing the passing solutions during training reduced the signed first-minus-last accuracy gap. The interaction subtracts the effect for reduced lists from the full-list effect.

- `pass` compares the last boxed answer with the key under the original grader.
- `eligible` marks the 149 problems in the strict rational check. Read `strict` on those problems only.
- `winner_copy` and `any_copy` check exact text matches with the passing solution and with any displayed solution after trimming.
- `missing` marks missing boxed answers. `capped` marks replies reaching the generation limit without a stop.

The study requires positive full effects and interactions in every fit for each writer, with positive adjusted lower endpoints. All intervals resample problems and fits jointly, retaining all comparisons on a problem together. Three fits give limited information about training variation. This audit starts from recorded grades. It cannot verify training, sample selection or the answer parser against raw text.
