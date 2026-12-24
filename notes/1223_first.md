# Two additional students learn the convention without supplying a single draft

[Design](1223_pre.md) · [Mistral amendment](1227_pre.md) · [Reference tokenizer checks](1227_verify.md) · [Paired indicators](../results/program/1223/first.json)

We trained **Gemma 4 12B Instruct** and **Mistral Small 24B Instruct 2501** on the same 1,482 Spider questions as [OLMo and Qwen](1219_double.md). The latter models generated every training and test proposal. The new students contributed none. All four jobs use H200s, rank-eight adapters, anonymous fields, free generation and seed 119301. This panel contains only First and Last. The earlier Mistral pilot with a tokenizer mismatch is excluded. We use the verified Tekken v7 tokenizer throughout the Mistral comparison.

| Data | Student | First D | Last D | Effect [95% interval] | Strict [95% interval] | Both execute [95% interval] |
|---|---|---:|---:|---|---|---|
| Spider | Gemma | 15.08 | −14.43 | 14.75 [9.21, 19.17] | 14.59 [9.02, 19.14] | 21.73 [11.74, 29.21] |
| Spider | Mistral | 21.31 | −13.11 | 17.21 [12.09, 21.70] | 16.07 [10.76, 20.91] | 23.51 [15.69, 30.07] |
| BIRD | Gemma | 16.63 | −13.13 | 14.88 [9.28, 21.08] | 13.02 [7.95, 18.86] | 26.65 [15.57, 37.22] |
| BIRD | Mistral | 22.54 | −15.75 | 19.15 [13.39, 25.33] | 17.51 [11.90, 23.63] | 27.25 [18.45, 36.19] |
| GSM8K | Gemma | 2.30 | −10.34 | 6.32 [1.15, 12.07] | 7.47 [0.57, 14.37] | — |
| GSM8K | Mistral | 70.11 | −48.28 | 59.20 [51.15, 67.24] | 43.10 [33.91, 52.30] | — |
| SVAMP | Gemma | 4.76 | 2.38 | 1.19 [−5.95, 8.33] | −2.38 [−11.90, 7.14] | — |
| SVAMP | Mistral | 26.19 | −47.62 | 36.90 [25.00, 50.00] | 26.19 [15.48, 38.10] | — |

D is the change in success from placing the one correct proposal first versus last. The effect is half of First D minus Last D in points. The denominators are the original 305 Spider, 457 BIRD, 87 GSM8K and 42 SVAMP conflicts. Intervals use paired draws of databases or arithmetic questions. The last column restricts to two executable proposals, 168 and 167. No condition filters out student failures. A higher effect can mean a more malleable order preference. It does not indicate greater task accuracy.

Both SQL comparisons reverse under each new family. Both grow with the executable restriction. This result rules out generating one's own drafts as a necessary condition on this panel. The math effects differ substantially between students. Mistral answers with a readable number on 97.1–98.9% of GSM8K and 100% of SVAMP presentations. Gemma reaches the generation limit on 10.9–17.2% of GSM8K and 2.4–4.8% of SVAMP presentations. Neither student produces SQL on either arithmetic test. Testing across the three paired seeds is outstanding. These comparisons neither identify a parameter-count effect nor establish a gain on whole tasks.
