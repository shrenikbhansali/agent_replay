# The transferred controller rarely decides to stop

22 December 2026. [Design](950_pre.md) · [corpus](940_split.md) · [teacher-forced predecessor](940_results.md) · [certified directories](../results/program/950). Six initial pilots on 48 development scripts, 169 user messages. All six agents complete **zero** whole scripts with feedback. All complete zero without feedback. In the result file, `scripts.n` is the sum of each script's number of messages. Count the 48 records in `script_rows` for the script denominator.

| Agent | Final hits /169 | Prefix hits | Lost after hit | Responded DONE | Hits with DONE | Hit on first request /48 | Hits without feedback /169 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Granite 8B cold |5|6|1|3|0|5|6|
| Granite 8B parent |20|26|6|0|0|11|15|
| OLMo 3 7B cold |0|0|0|6|0|0|0|
| OLMo 3 7B parent |15|21|6|10|0|10|13|
| OLMo 2 7B cold |4|6|2|20|1|1|2|
| OLMo 2 7B parent |12|17|5|0|0|5|12|

Every success requires the reference public state and coverage of the reference replies. The invocation prompts use a custom one-call parser and a maximum of eight decisions per request. A repeat with unchanged response and state also ends a request. Even granting an early-stop oracle, only 17–26 user messages out of 169 are ever correct under a parent. Forcing one query then stopping would miss multi-call work. The parents also fail to stop of their own accord on any correct turn. A controller trained only on isolated API proposals is a poor instrument for demonstrating long-horizon improvement.

**Reproducibility.** Python set iteration can change a simulator error string. Initial verification 7879093 failed for GPU 7879092, then CPU 7879207 reproduced the original hashes and ran the original verifier. See [reconciliation](../src/reconcile950.py) and [fixed launcher](../src/fixed950.py). All numbers above come from verified summaries. No data from the 89 additional tasks. The floor does not show that feedback has no value. Any stronger claim needs a competent controller, a more suitable tool format and explicit stopping practice. Keep these negative results visible.
