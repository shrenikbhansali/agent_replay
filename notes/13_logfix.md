# Recovering run metadata

In the inaugural CLINC jobs the completion record constructor defines “eval” twice (eval token count and a nested timing table) and crashes after training, adapter, training metrics, per-view wall times and all predictions are saved. Do not edit or relabel those failed allocations as successes. Recover views and timings to a separate recovered.json only where all evidence files and exact exception match. Mark peak memory and total python time missing, retain Slurm cost. Correct future writes to use metrics_time and keep the parameter settings unchanged. Check reload exactly on these first adapters in a separate audit. A GPU startup failure before training was separately resubmitted on a different node.
2026-12-15T03:45:50+00:00
