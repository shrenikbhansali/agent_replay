# Changing the order of two true sentences can change which map appears

[Protocol](1115_pre.md) · [greedy generations](../src/language1115.py) · [report](../src/report1115.py) · [three Coin learners](../results/program/1115/threecoin.json) CPU 7895663. All development. Granite 8B, Phi-4 and OLMo 2 13B. Original Mistral coin-selected verified log, no further parameter updates. The primary criterion calls for seven learners.

The original instruction identifies the first and second coordinates in order. For this test we explicitly name the positions and give one sentence for each. We can put the sentence about the second coordinate first. The earlier client and the current client receive independently chosen orders. Every version gives exactly the same facts. The token histogram is identical within each question for all four versions, after applying the actual template. The server sees no change.

| How the two descriptions are written | Correct map | Exact opposite | Valid |
|---|---:|---:|---:|
| No service names, same sentence order | 89.93 | 4.91 | 95.31 |
| No service names, different order | 45.98 | 42.64 | 89.58 |
| Service names retained, same order | 88.49 | 6.09 | 95.23 |
| Service names retained, different order | 47.02 | 39.86 | 88.02 |

For comparison, on the original instructions 99.27% of maps and 96.00% of sets of eight are correct. Exactly the wrong map appears on 0.04%. Reversing the order on just one side of the new description raises opposite-image frequency by **37.73 points [36.96, 38.50]** without service names and **33.77 [32.90, 34.65]** with them. Unnamed effect by learner +26.31, +47.84 and +39.03. The extra protection from naming the clients is 3.96 points [3.19, 4.72] on this contrast. On the unnamed version, wrong but nonblank images rise from 5.38% to 43.48%.

For neither set of descriptions is **any** of 600 model-region pairs correct across all 32 calls. No independence is assumed across calls or model fits. Intervals repeat the same geographic pairs across learners. An interpretation based on the order of mention predicts 66.28% of the images under the unnamed condition. This leaves substantial error even for that interpretation. The intervention measures dependence on word order and positions. It cannot show that a learner explicitly compared axis names. [1121](1121_pre.md) asks if the dependence itself can be changed by pairing training sentences differently at fixed semantics. [1128](1128_pre.md) asks about actual collectors.
## All seven on Coin

[CPU 7896217](../results/program/1115/sevencoin.json) completes the primary comparison. The increase in exact opposite images when only one declaration reverses the sentence order on Text is **34.62 points [34.17, 35.08]**. All seven effects are positive (21.91, 26.31, 54.25, 39.03, 47.84, 42.44, 10.56). Correct images fall from 89.58% to 51.81%, opposite images rise from 6.63% to 41.25%. Validity stays high, 97.36% and 94.54%. The criterion passes. The mention-order score is 65.42%, with just 0.57% passing all 32.

Named has 88.13% and 56.24% correct, with 8.24% and 36.18% opposite, a difference of 27.95 [27.38, 28.50]. The effects are 15.13, 18.06, 45.03, 35.53, 47.72, 36.56, −2.41. The last is OLMo 3.1 32B. Protocol labels reduce the seven-model contrast by 6.67 [6.13, 7.21]. Named scores 2.93% on all 32. These frozen weights answer the primary question about failures confined to new declarations. We need a comparison with previous checkpoints to distinguish effects of earlier training, which this panel does not do.
