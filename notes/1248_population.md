# Two new call-generation tests

[Study 1248 protocol](1248_pre.md) · [Data and scorer checks](../src/static1248.py) · [Private prompt construction and model runs](../src/calls1248.py) · [Eligible panels](../results/program/1248/population.json) · [Independent replay](../results/program/1248/population_checked.json)

| Public split | Calls | Distinct normalized requests | Resampling units | Max OLMo / Qwen input tokens |
|---|---:|---:|---:|---:|
| BFCL v4 simple Python + multiple | 400 + 200 | 500 | 500 requests | 679 / 687 |
| API-Bank level 1 API | 399 | 389 | 212 dialogues | 1,251 / 1,297 |

BFCL has 400 and 196 normalized questions within the two categories. They share 96 identities. Such pairs stay together in every draw. API-Bank clusters every call from a dialogue. No whole normalized input matches a training question in either the 1,482 Spider or the 720 GSM8K histories. This check leaves paraphrases and pretraining exposure open. All 999 fit both unaided contexts with 256 reserved output tokens. Test the suggestions separately once both solvers finish.

CPU jobs 7951946 and 7951947 reconstructed the pinned data, answer checks and tokenization. We derive a single acceptable answer for each BFCL case directly from the released alternatives, choosing nonempty required values and an individual option within each dictionary key. All 600 pass the pinned Python checker. The independent API argument scanner round-trips all 399 released answer strings, including 31 with embedded list text. All positive controls pass the strict criterion. Wrong function names, an extra argument, repeated calls and truncated answers all fail. Tools and generated expressions never execute. Reports will include any additional scorer failures on model output.

Run `python3 src/fetchbfcl.py` and `python3 src/static1248.py` from the project to retrieve and check the pinned wheel and API file. The latter command runs the positive and negative controls without a model. The two CPU preparation jobs require the verified prior training sets, frozen model tokenizers and Slurm. The repository excludes the underlying texts and private calls.
