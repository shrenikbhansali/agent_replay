# Sealing full generations without repeated vocabulary scans

20 December. [Timing probe](../logs/ed-tok511-7845441.log) · [wrapper](../src/seal511.py) · [original CPU jobs](../logs/replace511.txt) · [replacement jobs](../logs/program_cpu.txt).

The validator in [500](../src/read500.py) asks the tokenizer for its vocabulary size for every produced token. A single call took 31.27 ms for OLMo and 5.77 ms for Zephyr. One OLMo cell requested it 955,852 times. Cancelled the 16 sealing and grading submissions in the linked list, including an in-progress CPU validation. All GPU runs and outputs were retained. No successful receipt was replaced.

The CPU wrapper stores the integer once. It checks size, vocabulary digest and ID range before and after applying the original validator in full, including each output ID, end position, input order and training costs. The [first OLMo receipt](../results/program/500/olmo7/order1/vocabulary.json) took 30.28 seconds, [first Zephyr](../results/program/500/zd/order1/vocabulary.json) 30.58 seconds and [second Zephyr](../results/program/500/zd/order2/vocabulary.json) 29.58 seconds on the respective nodes. Estimates from the microbenchmark are not measurements of the complete uncached jobs.

| Run | Receipt job | Metric job |
|---|---:|---:|
| TRACE OLMo 7B order 1 | 7845453 | 7845456 |
| TRACE Zephyr 7B order 1 | 7845458 | 7845460 |
| TRACE OLMo 7B order 2 | 7845462 | 7845464 |
| TRACE Zephyr 7B order 2 | 7845466 | 7845468 |
| SuperNI OLMo 1B order 7 | 7845469 | 7845470 |
| SuperNI OLMo 7B order 7 | 7845471 | 7845472 |
| SuperNI OLMo 1B order 8 | 7845473 | 7845474 |
| SuperNI OLMo 7B order 8 | 7845475 | 7845476 |

This table records submissions. A panel is ready only when its grading receipt exists and verifies.
