# 1204 · Training infrastructure

On 23 December at 22:27 UTC, Slurm job 7933774 (bx168) exhausted H100 memory in the first ALFWorld unique-position comparison. It ended while fitting, before deployment. The error reported 68.19 GiB allocated and 10.32 GiB reserved but unused. Its attached verifier never ran.

Job 7933867 (bx171) uses the same manifest contents, device class, examples, seed and training code. The submit environment set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to let the allocator combine available memory. Fitting completed. Keep the failed job in the execution history. Only jobs with a separate successful verification can enter any analysis. GPU allocation strategies may differ in timing and peak memory use.
