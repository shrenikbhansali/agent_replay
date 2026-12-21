# Learning the exception can cost the next correction

15 December 20:47 UTC. All 33 OLMo 2 1B runs complete. [Raw generations](../results/cl/directory_olmo1/raw.csv), [by fact](../results/cl/directory_olmo1/items.csv), [matched contrasts](../results/cl/directory_olmo1/diff.csv), [means](../results/cl/directory_olmo1/means.csv). This is a simulated lookup task using five historical windows and the **same 82 posts** throughout. Percentages average seeds 11, 23 and 47. Ranges describe these seeds. One post contributes to both wordings and all histories. Source and protocol in [142](142_directory_pre.md).

## Evidence of loss

At the first edition the model handles an update to edition two 90.7% of the time, and a novel update to the name from edition three 62.2% of the time. Now ask directly about edition two, giving a sheet with a change to its edition-three name. Compare **exactly the same prompts** before and after learning edition two.

| History | D | F | R | J | Held-out F |
|---|---:|---:|---:|---:|---:|
| Before learning edition two |0.0|64.6|0.0|0.0|71.1|
| Blank |98.8|47.6|63.0|27.6|51.6|
| Unrelated |99.6|3.7|98.8|2.8|6.1|
| Practice with a different post's name |99.2|75.2|91.9|69.1|72.8|

Unrelated loses 61.0 points of F [46.3,80.5] from its own earlier checkpoint, and 43.9 [35.4,58.5] vs Blank. The corresponding losses on alternate wording are 65.0 and 45.5. Prior to training, correction is possible even with **zero** ordinary recall. Both names in a paired question appear on their respective sheets. This competent behavior with sufficient evidence is quite distinct from handling unrelated material or a historical query. The model gains 98.8 points on resistance.

## Last edition

The model learns the third-window name as a default. All changes in the test below refer to the held-out final window. Only the privileged branch sees those names during training. The prediction about a second loss is **missed**. Unrelated already scores just 2.8 F on this particular question at the previous checkpoint and falls by only 2.4 points. The final difference between alternative histories is large, but it does not demonstrate two successive events of forgetting.

| History | D | F | R | J | Held-out F | Held-out J |
|---|---:|---:|---:|---:|---:|---:|
| Blank |100.0|65.9|43.9|31.3|69.9|27.6|
| Unrelated |100.0|0.4|96.3|0.0|1.2|0.8|
| Unrelated, no old rehearsal |100.0|0.0|95.5|0.0|0.0|0.0|
| Practice, other post |99.2|82.5|95.5|79.3|82.9|76.0|
| Practice, previous name |99.6|44.3|94.3|41.9|50.8|46.7|
| Confirm only |100.0|4.9|95.9|3.3|9.8|6.9|
| Practice prompts, always ordinary |99.6|0.8|95.1|0.4|1.6|0.4|
| Repeat ordinary |100.0|2.0|96.7|1.6|5.3|4.1|
| Same practice, shuffled |100.0|63.4|95.9|60.6|65.0|60.6|
| Privileged next name |99.6|92.7|93.5|87.4|91.5|85.0|

F is 1 success in 246 post-by-seed comparisons in Unrelated, 162 in Blank, and 203 in permutation practice. The mean deficit vs Blank is 65.4 points [50.0,78.0] even within the same ordinary successes (all 82). R gains 52.4. Using an exact parser on the model's generated key and falling back to its blank answer gives 100% J on this endpoint for Unrelated. The log dictionary also solves it. Key questions were explicitly supervised. If the interface exposes this kind of key, use a resolver. The closed task gives no reason to prefer fine-tuning over a reliable external record.

At the end of training, on editions one and two respectively, ordinary D for Unrelated is 98.4 and 99.2, and on practice 97.6 and 98.8. Without replay it is 0.0 and 0.0. Prior rehearsal retains edition one's already taught correction to edition two (Unrelated F 89.8) and even a novel version to edition three (69.9), while edition two's correction to the **same edition-three name** is only 3.7. The exact sheets and templates differ across these questions. A version-controlled test is warranted.

Practice uses a hypothetical name from a different post in the same register, supported by the supplied key and ordinary queries. This clears the joint-success thresholds against repetition and ignoring practice. Real rollback misses the eight-point tolerance badly, trailing by 37.4 J. Shuffling exactly the practice rows costs 18.7 J [6.1,36.6] in the familiar template and 15.4 [6.1,31.7] in unseen wording. Shuffling breaks co-occurrence with current defaults, co-occurrence across the two modes, stepwise proportions and local timing. It does not yet isolate the role of pairing.

## Verification

CPU 7775434 support, 7775493 preflight, 7775936 independent report. All 63 learned phases checked against original log hashes, frozen code, curves, adapters, pairing and probe hashes, 204,180 generated answers plus 5,166 keys, no truncation at 48 tokens. 17 H100 and 16 H200 jobs, 4,777 GPU-seconds total. The public facts are retrospective and may occur in pretraining. The directory interface, index by a former name, and protocol are constructed. The larger-scale check has its own frozen plan 147 and was queued before complete controls were available.
