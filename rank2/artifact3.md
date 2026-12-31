# Should a Judge See More Answers?

This anonymous package checks the paper from aggregate results on a CPU. It contains the submitted PDF, manuscript sources, forecasting records, aggregate reports, table and figure generators, and exact finite examples. All commands run offline with existing local tools. No account, GPU, archive download or model weights are required.

## Run in an empty extraction directory

Use Bash, Python 3.10 or newer and enabled Python assertions. Run the following commands from the root of the extracted package. Each checks file integrity and works in a fresh disposable directory. The frozen PDF is [paper/ranking-systems/paper.pdf](paper/ranking-systems/paper.pdf).

~~~bash
bash check.sh --quick
bash check.sh
~~~

The first command needs only Bash, ordinary Unix utilities and the Python standard library. It checks the forecasts and expansion arithmetic, verifies the finite games with rational arithmetic, and regenerates all five numerical tables. It compares the generated TeX with the frozen table digests.

The second command also uses NumPy, Matplotlib and Poppler's `pdftotext`. It checks the table cells and selected text against the frozen PDF, then creates all three figures as PDF and PNG. The reference figures used Matplotlib 3.7.1. The script reports whether their PDF bytes match. Backend, font and library versions can affect the bytes. A successful run ends with `PASS v3 --full`. To keep the results, set `V3_WORK` to a directory which does not yet exist.

~~~bash
V3_WORK="$PWD/outputs" bash check.sh
~~~

Look in `outputs/rank2/figures/` for the plots and `outputs/paper/ranking-systems/build/` for the regenerated tables and their numeric cells in `verification.json`. The generated tables draw on the reports under [rank2/evidence](rank2/evidence) and the expansion forecast under [prereg](prereg).

## Optional typesetting

For the full rebuild supply your local [ACL styles](https://github.com/acl-org/acl-style-files), with `acl.sty` and `acl_natbib.bst` in a single directory. Install all dependencies locally before running offline. Use `pdflatex`, `bibtex` and Poppler's `pdfinfo` as well as the plotting and text-extraction tools. The TeX installation should include the packages used in [main.tex](paper/ranking-systems/main.tex) and the style file, including the Times fonts, microtype, booktabs, AMS math, hyperref, natbib and line numbering. Set `PATH` to the desired TeX installation.

~~~bash
ACL_DIR=/absolute/path/to/acl-style-files V3_WORK="$PWD/typeset" bash check.sh --latex
~~~

This runs the full checks first. The compiler then uses the freshly generated figures and tables with shell escape disabled. The rebuilt paper goes to `typeset/paper/ranking-systems/paper.pdf` beside `reference.pdf`. The build treats TeX and bibliography warnings, overfull boxes and failed text checks as errors. The submitted PDF used pdfTeX 1.40.29 and has 15 pages. Other ACL styles, font versions or Poppler versions may alter wrapping, pagination or text extraction and can require inspecting the logs. Byte identity across toolchains is not assumed. The ACL files are external dependencies.

## What to check

* [Expansion arithmetic](rank2/expansion_check.py) compares the archived forecast to the aggregate assessment, checks consistency with the auxiliary and coalition reports, verifies the decomposition over widths, and recomputes multi-task means and forecast errors. [Figure 1](rank2/fig_expansion.py) reconstructs the curves and paired intervals.
* [Sixteen-system examples](rank2/sharp_game.py) reconstruct both families of layouts, pair balance, success counts and the small minimax games. [An independent checker](rank2/game_audit.py) builds the lines via affine spans, checks the common comparison records and tests exact balance repair. [Other sizes](rank2/size_game.py) verifies the fractional count tables for 20 and 31 systems. [Figure 2](rank2/fig_design.py) uses the exact layouts. No solver is required.
* [Figure 3](rank2/fig_information.py) draws Natural Questions curves and intervals. [Table rendering](paper/ranking-systems/display.py) and [manuscript audit](paper/ranking-systems/audit.py) check the archived statements against aggregates, including the translation and RAGTruth analyses. Prose checks search for selected formatted numbers and intervals. They cannot verify every sentence, associating every number with its intended claim, or the validity of an upstream annotation.

## Scope and provenance

[SHA256SUMS](SHA256SUMS) covers each released file other than the checksum list. [PROVENANCE.json](PROVENANCE.json) records the source hashes before packaging, the public report hashes and their dependencies, and reference hashes for the rendered tables and figure PDFs. The source hashes identify the original snapshots. The checksums establish internal consistency and supply no independent timestamp for the study.

The anonymous copies omit scheduler fields `job`, `source_job`, `assessment_job` and `forecast_job` at any depth. They carry updated SHA-256 links where one redacted report refers to another, serialized in input key order as indented JSON. The numerical reports and forecast decisions are unchanged. Hashes of external inputs remain provenance references. The package copy of `make.sh` obtains TeX from `PATH` and styles from `ACL_DIR`. Manuscript text and computation scripts retain their source hashes.

This is an aggregate audit. It does not rerun inference, reconstruct unshared item-level scores or responses, refit on private inputs, regenerate resampling draws, or establish that the original data collection followed the stated timing. Numerical comparison reports from independent runs are archived summaries of those checks. The paper and bibliography identify LLMRouterBench, Stanford HELM Natural Questions, RAGTruth, WMT and the other evaluation sources. The package conveys no redistribution rights in third-party records or model outputs.
