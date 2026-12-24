# Both tool proposal inventories are frozen

[Plan](1248_pre.md) · [Population](1248_population.md) · [Serialization correction](1248_order.md) · [Proposals as flags only](../results/program/1248/bank.json) · [Independent verification](../results/program/1248/bank_checked.json)

OLMo 3 7B Instruct and Qwen3-8B generated a call unaided. Correct means accepted by the static Python checker on BFCL or matching the complete parsed request on API-Bank. The two proposal jobs 7952205 and 7952280 passed independent CPU checks. Jobs 7952284 and 7952336 reconstructed the bank separately from raw tokens, including prompt lengths, stopping decisions, syntax checks and every eligibility flag. All 999 requests fit in both orders under both tokenizers. No static checker exceptions occurred. No calls were executed.

| Source | n | OLMo, correct / parsed / name | Qwen, correct / parsed / name | Sole winner | Both parsed, sole winner | Neither passes, both present |
|---|---:|---:|---:|---:|---:|---:|
| BFCL simple Python | 400 | 350 / 379 / 379 | 382 / 397 / 396 | 48 | 28 | 10 |
| BFCL multiple | 200 | 177 / 190 / 189 | 189 / 197 / 195 | 23 | 13 | 5 |
| BFCL pooled | 600 | 527 / 569 / 568 | 571 / 594 / 591 | 71 | 41 | 15 |
| API-Bank level 1 | 399 | 256 / 319 / 308 | 299 / 364 / 354 | 58 | 23 | 91 |

On BFCL, OLMo alone wins 14 conflicts and Qwen alone wins 57. On API-Bank the counts are 8 and 50. The subsets where both parse retain 10 and 31 wins on BFCL and 7 and 16 on API-Bank. A general preference for one solver can have a large effect on average accuracy here. We will test both anonymous display orders on each item, with frozen reader weights and instruction. The 23 API-Bank conflicts with two parseable calls particularly limit precision.

OLMo has one unfinished BFCL call and two unfinished API-Bank calls. Qwen completes all calls. On BFCL strict success counts are 521 and 571. On API-Bank, 244 OLMo outputs literally match the stripped gold call and **zero** Qwen outputs do. Qwen omits the optional API-Request prefix on every parsed response. This is why we retain both the prespecified structured grade and the exact-match sensitivity. The agreement of the arguments does not imply equivalence under real execution. The work proceeds without altering the inputs, markers or grading.
