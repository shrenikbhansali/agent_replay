# A published harness stream forces old and new tools into the same plan

20 December 2026 · [Source boundary](699_pre.md) · [Eight-domain table](../results/program/700/by_domain.csv) · [Stage manifest](../results/program/699/stages.csv) · [Acquisition](../src/obtain699.py) · [Census](../src/catalogue699.py) · [Independent SQL check](../src/recheck700.py)

**All 120 later adaptation requests in EvoHarnessBench's enterprise tool streams mix old and new tools.** This is a particularly informative benchmark for an agent that can practice old decisions in its weights, consult prior experience and choose tools under a growing harness. Copying a past set cannot complete a later request. Selecting only new names fails too. The result concerns supplied annotations, before any agent is trained or run.

## Which release and which rows?

The [authors' project](https://mas-orchestra.salesforceresearch.ai/evoharness/) links to a [tool release](https://huggingface.co/datasets/ZixuanKe/evovling_tools/tree/6c2c2d9af15b12b678940ad4e23f976cdb85b150) with more material than the paper's main experiment. We used the eight EOG domains listed in [Table C.1](https://arxiv.org/pdf/2609.04280#page=20). The adaptation files match **all 32** stage counts and catalogue widths. We excluded enterprise_tri_hybrid, the ALE source and the other evolution axes. No official test file or hidden reference skill was acquired. Each domain starts with its own empty history. The 32 files total 2,720,836 bytes. The [source checks](../results/program/699/verified.json) cover the revision, Git blob checks, acquisition plan, stages, row-level hashes and derived counts. An independent [SQL pass](../results/program/700/verified.json) read the 194 rows again and reconstructed the results from the introduction and first annotation dates of each name.

There is one constant ordered list per stage, strictly growing in each domain. There are 194 distinct IDs and normalized requests. There are 189 distinct reference sets. No set equals one from a strictly earlier stage of its domain. Eight rows mention a tool more than once in the reference *list*, yielding 24 excess mentions, with a maximum multiplicity of ten. For the set calculations, count each tool once per request. Preserve all multiplicities if evaluating call histories. The annotations provide no guarantee that the names must actually be called in the listed order.

## Decomposing a new request

A name is old if present in the last released list. It is witnessed if a strictly earlier adaptation request actually has that name in its reference set. A single name used in two different requests contributes two memberships. All counts below concern the stages after the first one.

| Domain | Requests | Old memberships | Previously witnessed | Newly released | All required |
|---|---:|---:|---:|---:|---:|
| Calendar | 6 | 41 | 34 | 10 | 51 |
| Customer service | 26 | 213 | 197 | 41 | 254 |
| Drive | 6 | 33 | 32 | 6 | 39 |
| Email | 20 | 75 | 44 | 22 | 97 |
| Human resources | 26 | 185 | 151 | 43 | 228 |
| Hybrid | 17 | 115 | 79 | 21 | 136 |
| IT service management | 10 | 57 | 51 | 12 | 69 |
| Teams | 9 | 57 | 54 | 13 | 70 |
| Total | 120 | 776 | 642 | 168 | 944 |

Of 944 memberships, 642 (68.0%) have previous supervision, 134 (14.2%) were available without previous supervision, and 168 (17.8%) are newly available. In 115 of 120 later requests there is at least one previously witnessed tool. In 71 a required old tool has never appeared in the earlier reference sets. Exactly 84 later requests require one newly released name. In total 74 first-stage requests supply 511 memberships. The entire training set has 1,455 memberships.

A lexical search using only the request and older requests covers 344 of the 944 names with its top match and 510 with the union of the top three sets, before charging for the size of each set. It cannot cover a complete later target. By contrast, telling the agent to always include something new could mimic useful adaptation at arrival even without processing the request. A previously acquired skill can need **zero** newly introduced tools when used later. Evaluation must include both cohorts at every step.

## Why this matters for the design

In the [published construction](https://arxiv.org/pdf/2609.04280#page=5), tasks are assigned to the earliest feasible stage. Every incoming task needs a newly available capability by construction. That part of the result is a check, not a discovery. The universal simultaneous need for older tools on these adaptation rows and the breakdown into witnessed and merely available tools provide extra information. The procedure induces a real correlation between the displayed snapshot and the most recent required capability. Storing a perfectly correct old prompt preserves this correlation. A replay strategy can make the policy practice choosing among all currently legal actions. We must test whether it can do so while preserving the ability to add a genuinely new action when appropriate.

One request includes the literal spelling of four required names. The system prompt mentions at least one required name on 44 of the 194 requests. Record exactly which fields the method uses. The reference set and verifiers can never serve as deployment context.

For selection experiments the [independent count](../results/program/700/by_domain.csv) shows a real budget issue. **21 of 194 requests need more than ten distinct tools**, 18 of them in later stages. The maximum is 16. Report recall and complete-set coverage at 10 with that ceiling, and the same quantities at 16. Treat selection separately from task execution. The [upstream simulator](https://github.com/ServiceNow/EnterpriseOps-Gym/blob/271f2c357f763376997dfd16807fcde2474ae41b/README.md#L39-L51) grades final database state and permits other valid plans. Our aggregate counts use only the associated adaptation rows.

For any later reproduction, reconcile the denominators before claiming comparability. The EOG rows in Table C.1 sum to 455 test records and the ALE row lists 104. [Table 2](https://arxiv.org/pdf/2609.04280#page=7) labels the tool results 454 and 63 tasks. The two tables alone do not specify which records entered each denominator. We have no basis to attribute a cause or to infer the authors' executed evaluation subset.

