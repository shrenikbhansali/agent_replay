# Which parts of an example show up in the answer?

20 December 2026, development analysis. [Design](468_pre.md) · [code](../src/align468.py) · [common random numbers](../results/program/468/grid.csv) · [independent random numbers](../results/program/468/independent.csv).

Within each request, sampling column and training draw, find SQL operations present in some retrieved rows and absent in others. Average the gap in the frequency of that operation in the generated program, comparing rows where it was present against rows where it was absent. Then average within each request over varying operations (zero when none vary) and over columns, draws and requests. The operation parser strips strings and comments, matches tokens and uses more than one SELECT as a nesting indicator. A hit is an operation match under this parser. It does not establish a correct use of the operation.

| Constrained decoder, percentage points | Direct | Trained with demos | Difference (demo − direct) |
|---|---:|---:|---:|
| Related, shared randomness | 6.71 | −0.15 | −6.86 [−9.13, −4.80] |
| Related, independent randomness | 6.28 | 0.46 | −5.82 [−7.96, −3.85] |
| Low overlap, shared randomness | 1.58 | −0.14 | −1.72 [−2.47, −0.94] |
| Low overlap, independent randomness | 1.91 | 0.15 | −1.77 [−2.39, −1.15] |

The same 256 requests and three draws enter both sensitivity panels. Intervals resample the 28 databases conditional on these training draws. Foreign schema term matches under the constrained related condition are at most 0.03% per call, unsurprising given the decoder restriction. The shared-randomness frequency of a pair of rows giving two different executable results is 18.84% in D and 12.36% in M. Under independent sampling the corresponding frequencies are 18.69% and 18.11%. Variation in end results alone is a poor indicator of sensitivity to the evidence.

This is a descriptive association. Operation, task wording and source vary jointly and related prompts could simply make the same tokens likely. [469](469_pre.md) changes which reviewed answer is appropriate by changing only the demonstrations. That test can distinguish suppression of useful context from insensitivity to distractors.

