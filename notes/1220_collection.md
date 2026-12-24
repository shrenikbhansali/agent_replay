# Math tie inventory and template verification

Study 1220, 24 December 2026 UTC · [Plan](1220_pre.md) · [Checked inventory and candidate outcomes](../results/program/1220/collection.json) · [Separate verification](../results/program/1220/collection_checked.json)

On 768 GSM8K training questions, the two unadapted solvers generate once without advice. The checker uses the last number and records the final-line alternative from Study 1215. Treat truncation as a missing answer.

| Solver | Numerically correct | Strictly correct | Readable | Truncated |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 709 | 318 | 738 | 30 |
| Qwen3-8B | 720 | 710 | 759 | 9 |

Of the 768 pairs, 34 lack two readable numbers and 14 further pairs have no winner. We obtained 720 training examples before duplicating displays. The two solvers supply distinct correct worked answers on 692 problems. Thirteen unique wins belong to OLMo and 15 to Qwen. Thus only **28** questions directly teach which of two different numbers to accept. The candidate labels certify the final numerical value and make no guarantee about the calculation or rationale. The 42 and 87 natural disagreement cases on the evaluation datasets enter only after fitting.

## Reconstructing the prompts

Both generation jobs (7941729 and 7941824 in bx288 and bx289) passed the separate CPU checks using their own configured tokenizer settings. CPU job 7942254 then tried to rebuild both sets in a single process. It failed the additional prompt checksum comparison. It had used the default Qwen template in the shared reconstruction process. The generation and its own verifier had explicitly disabled thinking. The dependent check 7942269 did not run.

The [corrected reconstruction](../src/render1220.py) computes both template hashes and takes the one documented in each generator, using the original [bank code](../src/propose1220.py) and unmodified generated files. CPU 7942542 confirmed the default matches OLMo and differs for Qwen, and confirmed exact match of the model-specific rendering for **both**. CPU 7942579 repeated the check independently and compared the full token, grade and selection evidence. [First hashes](../results/program/1220/render.json) · [Second hashes](../results/program/1220/render_checked.json). No regenerated text, outcome or inventory change was needed.

The fitted math runs require both receipts. The [1221 aggregate analysis](../src/report1221.py) also uses the same renderer when reconstructing both students' training sequences in a shared CPU process. Each original job still pins and validates its own setup.

## Treatment checks

All policies use 360 updates with 2,880 presentations. On the distinct ties, the supervised worked solution comes from the first position in 2,768, zero or 1,384 presentations for First, Last or Equal. The final numerical value in **every training slot** must match the reference in every treatment. Separate first-seed token checks 7942585 and 7942626 give 1,017,012 input and 314,832 target tokens for OLMo and 1,113,256 input and 353,822 target tokens for Qwen. All four evaluation sets fit within the generation budgets.
