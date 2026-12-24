# Three checked answers per training problem

[Design](1241_pre.md) · [Enrollment](../results/program/1241/enrollment.json) · [Repeated check](../results/program/1241/confirmed.json) · [Constructor](../src/triads1241.py) · [Worker](../src/repair1241.py)

Two independent CPU jobs (7949937 and 7950053) reconstructed triples from the original distinct double successes. OLMo 3 and Qwen3 answered each training problem, and the third answer is its original training reference. Eligibility uses both tokenizers and every display and target combination. We keep the 512 eligible questions with the smallest prespecified hash per collection.

| Training set | Original ties | Repeated answer | Other exclusions | Eligible | Enrolled | Deployment sets |
|---|---:|---:|---:|---:|---:|---|
| Spider | 703 | 10 | 0 | 693 | 512 | Spider, BIRD |
| GSM8K | 692 | 0 | 0 | 692 | 512 | GSM8K, SVAMP |

The ten exclusions repeat the reference string after trimming spaces. For Spider we executed all three programs and required strict agreement with the reference on the training database. This cannot certify equivalence on all possible instances. For GSM8K we required the reference final number and did not verify every step of a solution.

Before fitting, jobs 7950123 and 7950124 reproduced one training sequence for each student, collection and credit rule. Each includes 512 steps, 9,216 teacher-forced sequences and 18,432 units of loss weight. The ordered token sequences are identical across all three rules, including the zero-weight rows. Nonzero rows number 6,144 for Visible, 3,072 for Hidden and 9,216 for Independent. Both marginal distributions of prompt and answer match exactly at every step. The joint distribution, the number of nonzero rows and gradient variance may change. The original solver prompts will also be evaluated separately under the two-answer training regime in [1240](1240_pre.md).

The [reporter](../src/report1241.py) will compare all prompt identities and populations to the earlier two-proposal reader. The [scorer](../src/score1241.py) reconstructs the intervals and gates from published binary outcomes and requires the populations and treatment controls to match. Neither the constructed questions nor the answer strings are included in the public records.
