# Probe loader correction

On jobs 7757038–7757043 the first loaded adapter reproduced saved probabilities, but PEFT load_adapter for subsequent adapters yielded discrepancies, e.g. up to 0.21544 in 7757038. Its additional-adapter path creates weights in the base dtype, loads weights, then autocasts. Replace it with a single FP32 adapter loaded into the same slots at full precision and verify parameter identity by direct comparison with safetensors. Keep the initial outputs as a failed check. Rerun the entire probe in fresh folders, compare against original predictions for all four arms, use only verified replays in the report. No new optimization. Another six jobs with the same cap within the overall resource ceiling.
2026-12-15T02:35:21Z
