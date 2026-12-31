# Checking the report-design results

Extract into an empty directory. From its root, use Python 3.10 or newer with assertions enabled. The main verifier runs offline using only the standard library. It should print PASS.

~~~bash
python3 -B -m rank2.release_check
python3 -B -m unittest rank2.test_rubric5 rank2.test_table_audit rank2.test_shape
python3 -B rank2/rubric3.py
python3 -B rank2/rubric5.py
python3 -B rank2/table_audit.py verify rank2/examples/table.json rank2/examples/certificate.json
~~~

For the first command add `--quick` to check only the optimal designs, Figure 1, the rotation LP and the aggregate edits. With no flag it also checks all 94 generator disclosures and both published comparisons. [Use the reader](rank2/table_audit.md) on a new finite-pool table or try the synthetic example. Keep the table and shape modules together. For the manuscript displays, install NumPy and Matplotlib, put pdftotext on PATH and run

~~~bash
cd paper/ranking-reports
python3 -B display.py
pdftotext -layout paper.pdf build/main.txt
python3 -B audit.py
cd ../..
~~~

## Provenance

* [Design proof and verification](rank2/ten.md). The two executable verifiers can check a grid from its certificate independently. To repeat the second in a writable scratch directory set RANK_PRIVATE to the destination directory and SLURM_JOB_ID to any local run label. Run `python3 -B -m rank2.grid_check rank2/evidence/reporting/optimum*.gz`.
* [Published rubric](rank2/practice2.md), [additional five-level constraint](rank2/rubric5.md) and [prompt-change comparison](rank2/practice.md). Only published measurements enter. The discrete examples are synthetic. The first audit uses unconditional rank intervals. The additional five-level calculation uses a shared singleton mean and a reported frequency statistic.
* [GPQA check](rank2/verify_gpqa.md). Use the pinned public release and index. The checker downloads only when instructed. It verifies the legality of every switch and the sharp bound.
* The anonymous sparse-edit receipts are checked against aggregate rank changes. There are no prompt IDs, prompt texts or scalar reward arrays. To test the stronger source claim on GSM8K, stage the eight public inputs as in the source section of [the data notes](rank2/blind_artifacts.md), then run `python3 -B -m rank2.source_gsm ../quant-inputs` in this package with NumPy and PyArrow. This verifies the original scores and all 720-order witnesses against the public archive. For College Math a source-level check needs separately obtained judge scores including two new model runs. This package supplies its aggregate check. Scoring, panel construction and witness code are included as research source. Re-creating that environment is separate from the offline audit.
* The generator audit verifies the supplied rounded accuracies against the mean rank profiles, the certified recommendations and the realized losses. M1 corresponds to the h7 key and M7 to h6. Measurement error due to unseen questions, human labels or alternate generators is outside the finite calculation. The aggregate census, scoring policies and their uncertainty simulations are provided for inspection. The original score joins and computation-heavy runs are not repeated in the offline test.

The data notes identify third-party sources and attributions. No owner endorsement is intended. Source data, model weights, prompts and API credentials are excluded. The package is a snapshot. Its offline verifier is independent of the research environment and scheduler. External ingestion scripts may require the original dependencies and separate upstream data access.
