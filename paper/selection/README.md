# What Do Agents Learn When Both Answers Are Correct?

[Read the working paper](selection.pdf) · [Research map](../../directions/assisted-practice/WAVE7.md) · [Earlier advice paper](../assistance/README.md)

The main SQL study has three paired seeds, the additional Gemma and Mistral students have two, and the remaining panels in this version include exploratory first-seed results. The draft separates an effect on disagreements, a change on each fixed deployment and the ability to succeed when both proposals fail. The appendix includes the source-label comparison and the interactive agents.

## Rebuild from the public repository

From this directory, use Python 3.12, NumPy, Matplotlib, TeX Live with the ACL style files and BibTeX, and Poppler. In our local environment the style directory is at `../../external/cl-code/acl-org--acl-style-files`. A TeX installation with [the ACL files](https://github.com/acl-org/acl-style-files) on its normal search path works too.

- `OPENBLAS_NUM_THREADS=1 python3 evidence.py` independently reconstructs the training counts, conflicts, effects, clustered intervals, deployment minima and paired reversals from the public records. No GPU, model download or access to the benchmark texts is required.
- `bash make.sh verify` runs the numerical checks, verifies hashes of all input cards and generated tables and figures, and builds the PDF using the committed vector exhibits. This path does not require Matplotlib.
- `bash make.sh` also regenerates the figures, tables and hash manifest from those cards. Use it when deliberately changing a figure or input selection. Font and library versions can change PDF bytes.
- `python3 assignment.py` checks the algebra of the two treatments by enumeration. `priority.py` recomputes the order measurements and linked decision counts.

[Evidence ledger](evidence.json) pins every input by SHA-256. [Derived files](figures/data_hashes.json) includes the plots, tabular data and analysis code. Each underlying result links to a generation and an independent verifier through job identifiers. These checks reproduce estimates conditional on the released flags. They cannot repeat the original benchmark scoring without the private generations.

## Study map

| Question | Protocol | Evidence |
|---|---|---|
| Does tie-breaking affect future disagreements? | [1219](../../notes/1219_pre.md) | [Three paired seeds with Equal](../../notes/1219_all.md) |
| Can the same question be passed in opposite orders? | [Exploratory 1226](../../notes/1226_reversals.md) | [Reversal cells](../../results/program/1226/1219_all.json) |
| Can a single tag govern accepting a draft? | [1212](../../notes/1212_pre.md) | [Development](../../notes/1212_two.md) |
| Does it control arbitration between two proposals? | [1217](../../notes/1217_pre.md) | [Spider and BIRD](../../notes/1217_first.md) |
| How much does a memory label matter? | [1216](../../notes/1216_pre.md) | [Both environments](../../notes/1216_first.md) |
| How much does accepting suggestions in general matter? | [1214](../../notes/1214_pre.md) | [Published splits](../../notes/1214_first.md) |
| Are the solvers' scores and SQL comparisons independent of the display? | [Enrollment](../../notes/1209_population.md) | [Clock check](../../notes/1209_time.md) |
| Can changing a derivation alter answers when the supervised number is fixed? | [1220](../../notes/1220_pre.md) | [Free generation on four tasks](../../notes/1220_first.md) |
| Can the student recover when both suggestions are wrong? | [1239](../../notes/1239_pre.md) | [Complete benchmark decomposition](../../notes/1239_first.md) |
| Can a superficial convention change which program succeeds? | [1230](../../notes/1230_pre.md) | [One-keyword intervention](../../notes/1230_first.md) |
| How do we measure deployment sensitivity and predict it on new solver pairs? | [1233](../../notes/1233_pre.md), [1234](../../notes/1234_pre.md) | [Fixed-order outcomes](../../results/program/1233/1219_all.json), [prospective comparison](../../notes/1234_first.md) |
| Can credit for an absent answer restore repairs? | [1241](../../notes/1241_pre.md) | [Three-answer experiment](../../notes/1241_sql_first.md) |
| How are arithmetic proposals and independent training examples obtained? | [1215](../../notes/1215_pre.md), [1220](../../notes/1220_pre.md) | [Proposals](../../notes/1215_drafts.md), [training set](../../notes/1220_collection.md) |
| Do unrelated students learn the same rule? | [1223](../../notes/1223_pre.md), [1227](../../notes/1227_pre.md) | [First seed](../../notes/1223_first.md), [two-seed data](../../results/program/1223/double.json) |
| Do checked programs pass when data change? | [1238](../../notes/1238_pre.md) | [Two database variants](../../notes/1238_first.md) |
| Do public collections expose a choice on ties? | [1231](../../notes/1231_pre.md), [1232](../../notes/1232_pre.md) | [Release audit](../../notes/1231_results.md), [H4 and PRM800K](../../notes/1232_first.md) |
| Do choices transfer to knowledge tasks? | [1224](../../notes/1224_pre.md), [1225](../../notes/1225_pre.md) | [Digits](../../notes/1224_sql.md), [letters](../../notes/1225_sql.md), [free responses](../../notes/1229_sql.md), [option text](../../notes/1235_sql.md) |
| What happens if no one offers a solution? | [1240](../../notes/1240_pre.md), [1245](../../notes/1245_pre.md) | [Unaided arithmetic and exact echoes](../../notes/1245_first.md) |

The paper has no new independent test reserve. Dataset names refer to benchmark populations evaluated with the documented local model and scoring protocols.
