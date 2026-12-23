# Different inference even after identical training

[Plan](1129_pre.md) · [worker](../src/device1129.py) · [sizes of changes](../src/report1129.py) · [receipts and metrics](../results/program/1129/changes.json) CPU 7895814. Granite 8B GPU 7895547 and OLMo 3 7B GPU 7895626. Both H100 reruns match the H200 losses, gradient norms, optimizer steps, inputs, padding, initial and final adapter hashes exactly. **Neither** passes the requirement for identical generations. All four answer arrays differ.

| Model | History | Token sequences changed / 1,600 | Parsed transactions changed | Correctness flips | Copy on conflict, H100 minus H200 | All eight, H100 minus H200 |
|---|---|---:|---:|---:|---:|---:|
| Granite | Agree | 13 | 13 | 9 | −0.375 | −1.00 |
| Granite | One | 16 | 13 | 10 | 0.000 | +0.50 |
| OLMo 3 | Agree | 1 | 1 | 1 | −0.125 | 0.00 |
| OLMo 3 | One | 25 | 23 | 6 | 0.000 | −1.00 |

Last two columns in percentage points. Retain the original hardware allocation for 1107 and timing and restart experiments targeting exact reproduction. For new studies that permit a choice of hardware, use one device class within each paired comparison, including all three river adapters for each learner. These differences describe this specific software and hardware setup. No attribution to a particular inference kernel.
