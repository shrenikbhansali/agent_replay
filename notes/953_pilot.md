# Reusing old executions as migration tests

22 December 2026. [Corpus and simulator](952_pre.md) · [outcomes](952_metric.md) · [generation](953_pre.md) · [tested rules](954_pre.md) · [post-hoc extension](958_pre.md). CPU 7879562 produced [paired results](../results/program/953/three.json) with three instruction models and certified offline searches. Every item gives the agent a **correct old action**. There is no need to infer the task from a request or conversation. This is a test of the ability to preserve operational effects across changed interfaces. It is insufficient evidence for a complete agent.

There are 229 unique synthetic historical edits on 84 customers in the evaluation pool with successful original writes. Evaluate all four revisions of each, 916 paired cases. Only 24 operation-by-version translation tasks (six methods). The primary outcome requires the same changed records and JSON reply as the old execution, using two explicitly documented normalizations. Exact commands, the unnormalized effect and unintended writes are separate. “Wrong” counts an unintended database change even if there was an exception. All tools run only on discarded snapshots.

| System | Equivalent /916 | Exact published command | Raw effect & reply | Wrong writes |
|---|---:|---:|---:|---:|
| Reuse old command verbatim |52|45|52|0|
| Published migration |916|916|815|0|
| OLMo 3 7B, current menu |204|204|148|5|
| Granite 8B, current menu |447|416|388|14|
| OLMo 2 7B, current menu |33|33|33|0|
| OLMo 3 7B, two labeled examples for this change |751|748|699|1|
| Granite 8B, two labeled examples |879|879|780|0|
| OLMo 2 7B, two labeled examples |295|295|295|4|
| 954 rule search, first candidate |592|483|536|0|
| 954 accepted write or checked effect, 73 probes |903|689|802|0|
| 958 Express, only check write |903|689|802|13|
| 958 Express, check effect |916|702|815|0|
| 958 Describe, write or effect |916|865|815|0|

Averaging the three initial models, direct translation achieves 24.89%. Adding the old declaration gives 29.11%. Two examples of the **correctly migrated** command help by 45.16 pp [43.72, 46.53] to reach 70.05%. Allowing lenient response extraction yields 73.44%. The three individual gains vary substantially. On deprecations the aggregate jumps from 1.46% to 91.56%. These intervals describe 10,000 paired draws of customers with all their commands, holding version definitions and models fixed. They provide little information on uncertainty over future interface changes.

**What does the old archive buy?** Use eight historical calls per old operation for shape and enum information. Select a mapping for each of the 24 changes from public documentation and historical fields. Require two successful tests of a candidate on old examples. No test customer is used to fit the rule. The original lexical ranking without any sandbox achieves 592 correct effects. Under 2, 4, 8 and 16 queries per change it approves 16, 22, 23 and 23 programs and reaches respectively 585, 842, 903 and 903 correct effects, abstaining on unresolved changes. Query totals are 48, 60, 65, and 73 after caching identical probes. Relative to the top-ranked rule, using 16 tests adds 33.95 pp [30.88, 37.14]. Verifying the returned write alone matches the stronger check. Using a prior from language model proposals does not improve this result for these three models. Granite and OLMo 3 tie at cost 77 and 87. OLMo 2 reaches 839 with 116 queries.

**After inspecting the miss.** One address operation requires a literal prefix and reverses the two address lines in the new signature. The [958 extension](958_pre.md) supplies a general grammar operator for a prefix quoted in the destination description. Checking only a write accepts swapped address lines, leading to 13 unintended writes. Requiring equivalent effects catches these (64 probes). Including description overlap, ordinal disagreement and explicit delimiter instructions in ranking also removes the failure (54 probes). Thus one can demonstrate silent corruption, but the strongest ranking does not need effect checking to win here. The final rules are tailored to this development benchmark. Use the initial search as the cleaner result. Neither result should be generalized to unconstrained tools.

**Why the scores differ.** The benchmark implementations sometimes accept an extra field, an existing delimiter or an omitted default. Thus a command different from the published one can produce precisely the published state. Conversely the published mapping itself does not meet unnormalized equality on every case. Preserve all scoring columns. A benchmark-specific operator, a known-good historical command, controlled old snapshots and a disposable current test harness are meaningful assumptions. Any end-to-end extension must score unassisted actions and failed translations in the denominator.
