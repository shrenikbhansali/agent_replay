# A strict invocation is a substantial demand on these stock agents

[Protocol](1076_pre.md) · [single-payload audit](../src/format1076.py). All cases reparse the same saved tokens, serve only bounded local parameter sets, and preserve all strict outcomes. The more permissive rule accepts exactly one directly usable JSON object surrounded by arbitrary prose. Nested outer wrappers are not automatically unpacked. This is an informative diagnostic, with no implication that it is safe in deployment.

| Agent | Approved under strict wrapper | Approved under single-payload rule | All-eight success on Window, Swatch, Daily, UTC (%) under latter |
|---|---:|---:|---|
| [OLMo 3 7B](../results/program/1076/o37.json) | 552 | 589 | 0, 2, 1, 0 |
| [Granite 8B](../results/program/1076/gr8.json) | 406 | 406 | 0, 0, 0, 0 |
| [OLMo 2 7B](../results/program/1076/olmo7.json) | 0 | 221 | 0, 0, 0, 0 |
| [OLMo 2 13B](../results/program/1076/olmo13.json) | 606 | 606 | 0, 27, 0, 0 |
| [Phi-4 14B](../results/program/1076/phi14.json) | 0 | 156 | 0, 0, 0, 0 |
| [Mistral Small 24B](../results/program/1076/ms24.json) | 0 | 0 | 0, 0, 0, 0 |
| [OLMo 3.1 32B](../results/program/1076/o332.json) | 835 | 835 | 0, 99, 0, 0 |

For example, Granite's UTC test produced 800 valid parameter objects inside the wrong response format. Mistral often supplied a JSON object with name and arguments fields instead of the requested name plus a flat object. The OLMo 2 7B and Phi-4 practice recoveries came entirely from Window. Those observations argue for a fairer comparison in which the caller supplies a [fixed opening](1078_pre.md). In particular, original empty enrollment is **not** evidence of an inability to understand the conventions. CPU records 7886487–88, 7886501–03 and 7886594–95.
