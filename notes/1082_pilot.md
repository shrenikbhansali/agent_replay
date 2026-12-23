# The old result is useful feedback but says nothing about a new value

[Design](1082_pre.md) · [gating and execution](../src/restore1082.py) · [results](../results/program/1082/stem.json) · [service receipts](../results/program/1082/requests_7887299.json). CPU 7887299. Run on the seven prefixed agents in 1078, no training. For each legal action replace the one edited field with its former value. Submit this candidate to the current read-only tool. Check if its bytes' digest equals the old result's. **Change** also requires that the field actually changed. **Carry** additionally tries the literal old arguments under the current client if the first check failed, using the model's edit on a match. Neither uses the desired value of that edit. **Edit** and **CarryEdit** require the requested field value to match the one extracted by a parser that knows the wording templates. **EditOnly** checks the requested field with no check on the object. All have the same model proposals.

## The training signal

Reexecuting at the old setting without looking up the requested field value admits **4,640** of 7,168 proposals, including every one of the 4,638 strong approvals. The only two false approvals in these practice records are legal Swatch calls from OLMo 2 13B with an incorrect new side length. Requiring a change removes neither. Also checking the requested edit reproduces every original admission bit. Without using the old output, checking only the requested field would admit another 2,173 wrong actions. This is a deliberately favorable environment with unambiguous isolated displays. The clock tool below is much harder.

## Two operations absent from all practice

First wording, all seven agents. Per 100 requests except all-eight, which is the percentage of groups with every required execution. Withheld includes malformed requests and blocked proposals. Utility gives one point to a correct result, minus one to an incorrect result, zero to a withheld action. Calls count extra verification requests without a cache. Output costs are unpriced.

| Rule | All eight | Correct | Wrong | Withheld | Utility | Extra calls |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 0.07 | 44.35 | 48.40 | 7.25 | −4.05 | 0 |
| EditOnly | 0.07 | 44.23 | 38.51 | 17.26 | 5.72 | 0 |
| Check | 0.07 | 44.23 | 4.37 | 51.40 | 39.87 | 92.75 |
| Change | 0.07 | 44.23 | 4.37 | 51.40 | 39.87 | 92.72 |
| Carry | 36.36 | 68.12 | 5.29 | 26.59 | 62.84 | 118.74 |
| Edit | 0.07 | 44.23 | 0 | 55.77 | 44.23 | 82.74 |
| CarryEdit | 36.36 | 68.12 | 0 | 31.88 | 68.12 | 107.22 |

Primary Change minus Direct is **+43.92 [43.37, 44.48]** in utility. This is achieved almost entirely by withholding actions. Only 9.0% of the original mistakes survive, at the cost of withholding roughly half of all decisions. The estimate breaks even against Direct at about 0.47 units per incremental read-only call under this particular loss. Under the second wording Change gains +40.69 [40.03, 41.39], and Carry yields 52.75 correct, 7.12 wrong and 40.12 withheld. For the two practiced operations on new values, first-wording Change lowers legal errors from 31.62 to 0.06 while preserving 63.73 correct. Carry reaches 69.54.

Daily orders reverse in the original responses even when copying is correct. On this operation Carry takes individual success on agreements from 8.68% to 89.18% while leaving conflicts at 92.11%. On UTC the original output can occasionally have the desired instant despite alternative arguments. Thirteen of 5,600 such clock decisions have an equivalent result without the exact arguments and are rejected by the check. The normalized clock can validate the old meaning yet leave the new time wrong. That explains residual errors after Change. A procedure with reliable access to the desired field does better on this task. Results are conditional on the current tools, fixed fitted policies, templates and costs. The [one-time converter](1075_pilot.md) solves more when the two conventions and the simple edits can be translated. Scripts for checking the display alone are much less informative.

The audit ran 12,526 unique calls across all modes, wordings and histories. Of those, 5,563 have a role in the restored checks and 5,760 are also in the original reference table. These distinct counts are smaller than online costs because each agent reuses the same questions. The confidence intervals resample paired groups within operation and hold the model set fixed.

## The same checks on the learned policies

[Paired audit](../results/program/1082/trained.json) 7888039 with [additional requests](../results/program/1082/requests_7888039.json). The 21 fitted policies of [1080](1080_pilot.md) stay fixed. Results on the original descriptions of the two tools absent from practice. All-eight is per group. The other columns count events per hundred attempted requests. Withheld includes failures to parse. The optional fallback tests a literal copy of the prior arguments with the agent's requested edit, using the prior outcome check.

| Training | Runtime check | All eight | Correct | Wrong | Withheld | Extra calls |
|---|---|---:|---:|---:|---:|---:|
| Replay | None | 7.36 | 51.35 | 45.70 | 2.96 | 0 |
| Half | None | 8.71 | 51.45 | 44.04 | 4.52 | 0 |
| Split | None | 7.21 | 47.48 | 48.31 | 4.21 | 0 |
| Replay | Change | 7.36 | 51.29 | 4.70 | 44.01 | 97.01 |
| Half | Change | 8.71 | 51.40 | 4.96 | 43.64 | 95.46 |
| Split | Change | 7.21 | 47.42 | 7.27 | 45.31 | 95.78 |
| Replay | Change and fallback | 42.93 | 70.79 | 5.15 | 24.06 | 117.62 |
| Half | Change and fallback | 41.36 | 68.96 | 5.37 | 25.67 | 113.97 |
| Split | Change and fallback | 38.50 | 65.80 | 7.66 | 26.54 | 115.12 |

Under changed documentation for these two tools, Replay with fallback has 57.25 correct and 6.86 wrong, compared with 51.70 correct and 10.64 wrong for Split with fallback. A scripted edit check together with fallback eliminates the remaining accepted mistakes here, by withholding additional answers. On the two practiced tools with original wording, Split already executes 97.51% correctly, so checking and fallback improve it by only 0.64 per hundred at a cost of 100.67 extra transactions. A useful rule with cheap read-only probes may be poor for costly, changing or stateful tools.
