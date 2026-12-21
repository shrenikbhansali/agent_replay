# A format repair increases shopping activity and still leaves the main task unsolved

20 December 2026. [Direct commands](527_pre.md) · [forced opening bracket](530_pre.md) · [scripted control](525_results.md) · [interface and population](521_results.md).

Direct language agents see the public page and clickable text. They have 15 commands to select an item, configure it and check out in the offline WebShop simulator. No real transactions occur. The second condition supplies the action stem, opens the bracket and closes the argument if necessary. This diagnostic was motivated by seeing the first OLMo failure. It changes both the type of action allowed and the completion parser. It is an engineered control.

| Reader on 384 acquisition requests | Steps | Valid searches | Valid clicks | Invalid | Checked out | Full reward | Mean reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| [OLMo 7B, direct](../results/program/527/olmo7/summary.csv) | 5,760 | 0 | 0 | 5,760 | 0 | 0 | 0 |
| [OLMo 7B, prefix](../results/program/530/olmo7/summary.csv) | 5,760 | 1,971 | 1,621 | 2,168 | 0 | 0 | 0 |
| [Zephyr 7B, direct](../results/program/527/zd/summary.csv) | 3,774 | 380 | 1,015 | 2,379 | 187 | 22 | 0.2448 |
| [Zephyr 7B, prefix](../results/program/530/zd/summary.csv) | 3,251 | 384 | 1,672 | 1,195 | 226 | 29 | 0.2917 |

OLMo generated 4,292 malformed actions and 1,468 unavailable choices in the direct condition. With the prefix, 3,592 commands are accepted. None leads to a purchase. Zephyr has a descriptive seven-win improvement from the prefix. A one-page lexical buyer wins 153 games and the version with previews wins 162 under the same step ceiling. A real learning result needs a meaningful control over action structure. The next [placement test](535_pre.md) uses the single-page controller's successes as an explicit source of supervision and measures the value of executing learned rules separately from extra training.

