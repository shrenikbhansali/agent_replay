# Table completion diagnostic

1 January 2027 UTC, after the [original base readout](../results/v4/signed_advice/table_baselines.json). All 5,580 unadapted Qwen3-8B responses reached the original 32-token limit. Some OLMo replies used prose or boxed text. This post hoc diagnostic keeps the exact prompt tokens on the no-hint and correct-rule views of all 519 affected questions and raises the greedy cap to 1,024 for the two unadapted models. No student is selected or retrained.

Report termination and original strict single-number accuracy, plus the fraction of all answers whose last written number equals the reference. Reject truncated answers for both grades. The last-number grade is a permissive check and can credit spurious numbers. Separate the two table formats. Report both models even if neither does well. This cannot replace the original pilot or establish competence of a trained student.
