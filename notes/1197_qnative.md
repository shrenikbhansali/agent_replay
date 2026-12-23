# 1197 · Repeated Qwen fits using the earlier GPU settings

[Strict control](1197_strict.md) · [Checks](../results/program/1197/qnative.json)

The two additional Qwen3-8B repetitions used the original native training configuration on H100. The example, target, initialization, data order and task prompt digests agree with their strict counterparts for each environment. Both native pairs yielded different final adapter tensors. In ALFWorld their recorded gradient norms differ as early as update 4 and their losses at update 5. In WebShop the first differences appear on updates 1 and 2 respectively. All 32 probed household responses were identical. One of 32 shopping responses changed. The strict pairs agreed exactly in both environments. These probes measure numerical sensitivity on seen records and do not estimate its effect on fresh trajectories. Jobs bx080, bx081, bx091 and bx104, aggregated by 7931056.
