# Naming the right post is insufficient at inference

15 December 21:56 UTC. 1B OLMo 2, 82 positions, three seeds. Same editions, update sheets and keys as 149. F requires following the reported assignment both when it confirms the registered holder and when it changes the name to an unseen future answer. A supplied key appears after the holder, before the list. Late supplies it after the list. Foil indicates a wrong post on the sheet. All cues apply to all five questions unless the dispatcher explicitly parses the mode and list. These are inferences at an already trained model. There is no evidence here about the effects of showing the post throughout training.

| Phase and history | Unmodified F | Own key F | True key F | Late F | Repeat holder F | Foil F | Own key J | Hard lookup J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior to assimilation |47.6|62.2|65.4|55.7|43.5|35.0|0.0|0.0|
| Unrelated |0.4|1.6|1.6|0.8|0.4|0.4|1.6|100.0|
| Blank |66.3|69.5|70.3|69.5|58.5|52.4|30.9|100.0|
| Practice |82.5|78.0|80.9|82.1|78.9|73.2|74.0|98.8|
| No old replay |0.0|0.0|0.0|0.0|0.0|0.0|0.0|100.0|

Edition 3 with a correction from edition 4, familiar phrasing. J has a ceiling of zero before the default for edition 3 is registered. The hard lookup uses the model's own generated key and ordinary name. A separately trained address lookup was part of these histories. No archive accuracy guarantee for past editions under missing replay.

**Forecast fails.** In the primary Unrelated condition the own-post cue yields +1.2 F and +1.6 J compared to an unmodified prompt. D is 99.6, the decoy in the wrong cue is never copied and the correction is usually ignored. Restricting this intervention to live questions with sheets yields only 1.2 J. The edition 1 versus 3 edited-only gap *increases* from 37.4 to 41.5 points, or from 36.6 to 39.4 on alternate wording. The model can state the key and the model can be shown the true key. It still gives the wrong name. This rules out the simple remedy of inserting the single missing datum in this format. It does not identify the underlying mechanism, or justify claims about all verbalizations. An external resolver still wins.

CPU 7776736 preflight, 7776741 first verification, 7776938 complete. 7 H100 and 8 H200, 1,096 allocated GPU seconds. 147,600 completed answer generations plus 1,230 key queries. One response truncated at 48 tokens on the Blank, seed 11, own key at edition 3. Scored as returned. Compared to 149, one generated key differs, 25 raw answers for edition 1 differ and 28 for edition 3. Maximum 8/820 per repeated edition in one job. Keep rerun-specific raw controls. [Per-case responses](../results/cl/bridge_olmo1/outputs.csv), [paired results](../results/cl/bridge_olmo1/effects_means.csv), [edition controls](../results/cl/bridge_olmo1/editions_means.csv).
