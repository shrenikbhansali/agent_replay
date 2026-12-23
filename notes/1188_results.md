# 1188 · WebShop indexing and price checks

[Plan](1188_pre.md) · [Rehearsal](../src/rehearse1188.py) · [Server](../src/site1188.py) · [Receipt](../results/program/1188/7927913/checked.json)

We reproduced each of the 1,181,430 stored prices from the ordered product ranges with seed 303. The 132,650 uniform draws gave exactly the same final RNG state as advancing the Python generator by that many draws. The price ranges and product order came from the full catalog verified in [508](508_results.md). This establishes one deterministic price realization. The original environment samples prices before setting its goal permutation seed.

We then replayed 48 known training requests using temporary aliases numbered 0 to 47. The original OLMo responses made 488 moves and 48 checkouts. The new local client matched every observation, legal action list, terminal score and session trace digest. All orders were simulated. The worker used the authors' full text index and checked each purchase independently from the selected product, options and price. This establishes that position zero and a separate session map work without changing behavior on the existing fixtures.

Job 7927843 stopped before attempting any session because changing the worker path invalidated the older client's source check. The new entry point validates the original client first, pins the separate worker, and instantiates the original TextShop transport with it. Job 7927913 passed. Only the 48 original training queries were used as probes. No official evaluation requests were opened or scored.

A later official client must reproduce all retained training goals from the published inputs in the same order and explicitly report the full identity range. The original publication and code use a [500 / 1,000 / 10,587 split](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/env.py#L25-L34). This rehearsal does not test enrollment on that split.
