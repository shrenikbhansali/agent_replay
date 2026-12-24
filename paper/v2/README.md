# What Do Agents Learn When Both Answers Are Correct?

[Read v2](selection.pdf) · [LaTeX entry point](selection.tex) · [Original manuscript](../selection/selection.pdf) · [Results ledger](../../RESULTS_LEDGER.md)

This is a separate anonymous ACL-style working paper. Its starting point is the original manuscript at `f97650b`. The evidence snapshot follows the ledger at `5d3946e`. The main argument ends on page 8. Appendix A begins on page 11.

Two collectors can agree on every single-winner example, show the same prompts and supply the same correct answers in each update. The assignment of answers to displays on ties still changes how a student responds to later disagreements. The paper distinguishes that effect from the ranking under fixed deployment orders, and both from the gain a practitioner can expect by changing the collection pipeline.

## Reading guide

| Question | Manuscript | Study and evidence |
|---|---|---|
| What changes when only ties are reassigned? | Sections 2–4, Table 1 and Figures 1–2 | [Spider](../../notes/1219_pre.md), [arithmetic](../../notes/1220_pre.md), [paired SQL](../../results/program/1219/all.json), [paired arithmetic](../../results/program/1220/all.json) |
| Why can a 38-point effect almost disappear? | Section 5, Figure 3 and Appendix G | [New pairs](../../notes/1234_pre.md), [forecast](../../results/program/1234/forecasts.json) at `2b12437`, [observations](../../results/program/1234/all.json) |
| What happens on new datasets? | Section 5 and Tables 19–20 | [KaggleDBQA and WikiSQL](../../notes/1252_pre.md), [forecast](../../results/program/1252/forecasts.json) at `eb07365`, [observations](../../results/program/1252/all.json) |
| Does choosing a derivation affect a function call? | Section 6, Table 2 and Appendix H | [Call protocol](../../notes/1248_pre.md), [arithmetic](../../results/program/1248/math_all.json), [SQL](../../results/program/1248/sql_all.json) |
| Does the timing of a shuffle matter? | Section 7, Table 3 and Appendix I | [One presentation](../../notes/1237_pre.md), [input matching](../../notes/1237_inventory.md), [SQL](../../results/program/1237/sql_all.json), [arithmetic](../../results/program/1237/math_all.json) |
| Can a student learn to go beyond the displayed answers? | Section 8 and Appendices F and J | [Three answers](../../notes/1241_pre.md), [credit weights](../../results/program/1241/sql_all.json), [three modes](../../notes/1249_pre.md), [paired results](../../results/program/1249/sql_all.json) |
| How broad is the effect? | Appendices K–N | [Additional students](../../results/program/1223/triple.json), [database perturbations](../../results/program/1238/all.json), [H4 and PRM800K](../../results/program/1232/all.json), [withdrawal](../../results/program/1245/math_equal3.json) |

The two prediction tests hold out different things. Both condition on solver scores. The decomposition of individual forecast misses is retrospective. The one-pass study changes input order even on single winners. Only the paired assignment study isolates training ties. The cue experiment gives the student a mode explicitly and compares routing against direct fallback. The source-label and interactive probes in Appendices O–R are separate, earlier experiments. The later assisted-replay withdrawal and recovery studies have a different intervention and are outside the main claims.

## Building locally

Run from this directory in the repository. Use TeX Live with [ACL styles](https://github.com/acl-org/acl-style-files), BibTeX and Poppler. The build also checks the local paths used by the earlier manuscript. To work with result files use Python 3.12 and NumPy. Regenerating plots additionally requires Matplotlib. On ICE, source `../../env/activate.sh` first.

| Command | Work performed |
|---|---|
| `bash make.sh pdf` | Compile the paper using the committed exhibits. |
| `bash make.sh check` | Check input and exhibit hashes, test the new contrasts against their component estimates, then compile. |
| `bash make.sh render` | Regenerate all tables, figures and the manifest from pinned summaries, run the same component checks and compile. |
| `bash make.sh verify` | Also run the original computationally intensive record and interval checks against the updated inputs. |
| `bash make.sh` | Run the numerical checks, regenerate the exhibits and build the paper. |

[Input hashes](evidence.json) map names to result files. The [derived manifest](figures/data_hashes.json) tracks exhibit sources and outputs. [New exhibits](campaign.py) use the published summaries for the new panels. [Original checks](evidence.py) reconstruct selected paired estimates and intervals from released flags. Neither path reruns model generation or independently grades hidden solutions. The underlying benchmark texts, trajectories and checkpoints stay outside this folder.
