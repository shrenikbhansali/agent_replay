# Does continued practice change what the program should learn?

Dec 17, 05:28 UTC. Exploratory follow-up. The 1B 319 model from pool A has reached 40.41% alone and 52.65% with the transfer-based 321 controller at four inspections. Latest, stacking and the external-only agent are close, so there is no clear advantage for the fresh-probe method. Pool B and 7B are not yet summarized. At the initial 48-step setting only 1,018 of the roughly 2,400 eligible A requests were ever used for gradient updates, and the observed in-sample and held-aside Brier scores are very close. A small update is a weak test of whether scoring the training data again can suppress useful votes.

### Protocol

Use two complete passes over both views of every eligible item in the currently arriving batch. After verification, practice each block once for two epochs and move on. No rehearsal of the previous blocks. One batch has one view of eight requests and their four pre-selected configurations. Each view has its own permutation. Pad a short epoch by reusing only the necessary first elements of that permutation (at most one request missing). Each optimizer step uses the binary objective, same LoRA, lr, seed and historical scores. All other settings as in 319. Use both 309 streams independently. The held-aside agents and the four comparison policies remain defined exactly as in 321. The same 678 development goals are already in use. No new rewards are paid by the learner. Replaying the same exploration data gives this learner the same number of supervised decisions at higher training cost and without inter-block rehearsal.

### Outcomes

Compare each 321 method before and after additional practice, time-specific gap between fit on earlier practiced and unseen tasks, and how much a fresh measurement changes a controller's reliance on the model. The comparison changes both number of updates and the schedule. Do not attribute it to either factor alone. For future more costly 7B tests, use timing and diagnostics of 1B first. If solver recomputation is numerically identical there is no reason to repeat an unchanged exploration policy.
