# Verify every recovered prediction and include unchanged weights

The initial CLINC reports were saved completely except the footer and peak memory. Replay the first seed's final models from original adapters including the two structured variants. Compare all test probabilities (including auxiliary intent distributions) with first-run outputs to 1e-5, not just scores. Retain the first run wall allocation and charge replay separately. Use fresh output files and fail on disagreement. Run the identical scoring code without any weight changes as a baseline for both datasets. Distinct readers, output labels and formatted inputs. No hidden labels. Two 15-minute jobs, QKVO initialization 11.
2026-12-15T03:46:32+00:00
