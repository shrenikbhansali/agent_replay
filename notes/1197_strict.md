# 1197 · A repeatable configuration for the main fits

[Motivation and plan](1197_pre.md) · [Four checked comparisons](../results/program/1197/strict.json) · [Analysis](../src/report1197.py)

We refit both OLMo 3 7B Instruct and Qwen3-8B from scratch on two different banks of the OLMo A collector's successes. These are 95 household tasks with eight examples each and 138 orders with ten examples each. Suggestions remain visible, as in the comparisons showing the largest unaided losses. Each complete fit was run twice as a distinct process with the same seed. We verified the input and label digests, device class, software environment, token budgets and initial adapter, then checked the final parameters, training records and output tokens.

| H100 fits | Steps | Identical final adapter | Identical training record | Identical greedy responses |
|---|---:|---|---|---:|
| ALFWorld, OLMo | 95 | Yes | Yes | 32 / 32 |
| ALFWorld, Qwen | 95 | Yes | Yes | 32 / 32 |
| WebShop, OLMo | 173 | Yes | Yes | 32 / 32 |
| WebShop, Qwen | 173 | Yes | Yes | 32 / 32 |

We set the cuBLAS workspace before CUDA initialization, enabled deterministic algorithms and disabled cuDNN benchmarking. The training function, cards, optimizer and examples follow the earlier protocol. The probe prompts come from training. They measure numerical repeatability. These four pairs offer no independent evidence of task success, reproducibility on another GPU class or insensitivity to training order. Retain multiple seeds. Comparisons to the earlier native kernel settings are distinct.

The first aggregation job 7930623 stopped when it omitted the two additional Qwen provenance fields installed by the worker. Job 7930678 explicitly required the hash of the Qwen setup code and the disabled-thinking flag in addition to all common fields. The fit and verification files were unchanged. The accepted comparisons come from bx080, bx081 and bx091.
