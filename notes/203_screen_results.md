# Use the evidence labels, withhold claims on full workflow completion

[Plan](203_external_screen.md), [reader](../src/cl_dolphin_audit.py), [summary](../results/cl/dolphin_screen/summary.json), CPU 7788081 checked 600 action tests with 583 string equality fields and generated a case table with SHA-256 6aff1f4da3b11cc7325b4eef1b3bbd8c577839769a6f975cd5f76d60a2e99a80. [DolphinBench](https://github.com/mem0ai/dolphinbench/tree/81cb6f8405b40a9e76089cef650806a80af06ea2) is a simulated benchmark with long, story-based histories. We read the histories and grading metadata. We did not run the benchmark.

|Persona|Actions|All user sessions|Referenced sessions|Grounded tests|One source|Exact field in evidence but absent in prompt|With public alternatives|
|---|---:|---:|---:|---:|---:|---:|---:|
|Morgan|200|3400|216|200|163|9|4|
|Alex|200|5011|168|200|159|14|13|
|Riley|200|5128|192|200|140|5|0|

Only 17 have a field meeting the specified public-directory conditions. These use exact normalized string matching on the equality checks, existing app state for the two personas supplying it and paths to a direct recipient or channel. Other app paths are possible. The screen undercounts paraphrases and intentionally ignores the many LLM judge rules. Just 15 of the 600 tests have no semantic field judge. Resist converting the benchmark into a case series on these 17.

The alternative is stronger. Every test ships with at least one source session, mapped via the factual claims required to act. See the [methodology](https://github.com/mem0ai/dolphinbench/blob/81cb6f8405b40a9e76089cef650806a80af06ea2/docs/methodology.md) and [registry](https://github.com/mem0ai/dolphinbench/blob/81cb6f8405b40a9e76089cef650806a80af06ea2/registry/facts.py). The labeled sources are sufficient evidence. A different session might still help. Use the union of source_session_ids, exclude related_history_session_ids, and allow multiple source sessions per action. No explicit mapping from actions to sources will be shown to a test-time agent. A retrieval result on these tasks concerns access to relevant history, not benchmark success or a live service.
