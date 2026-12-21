# The training pairing matters at both scales

16 December. [Plan](167_repeat_pre.md), [per-mode histogram check](167_repeat_audit.md), [1B](160_roles_results.md). CPU 7779311 first verified MU, UU and VU for all three seeds. CPU 7779121 independently verified all 48 OLMo 2 7B histories, 184,320 generated responses and zero truncated generations. Includes six existing histories, verified by hash. All training text, targets, token inventories and evaluation are as specified at 1B. [Raw paired differences](../results/cl/roles_olmo7/paired.csv), [means and ranges](../results/cl/roles_olmo7/effect.csv), [all output strings](../results/cl/roles_olmo7/outputs.csv).

| Current, archive | Current standard | Archive | Replayed edit | Future update E | Joint J | Both future assignments | Prior success, now failed E |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matched, unrelated |99.2|99.7|100|99.2|98.2|94.1|0.7|
| Unrelated, unrelated |99.2|98.8|99.3|56.25|55.2|37.1|41.9|
| Correct value under wrong subject, unrelated |99.2|99.0|99.9|15.6|15.5|1.3|81.9|
| Unrelated, matched |99.3|99.6|99.1|48.0|47.1|27.5|50.1|
| Matched, matched |99.3|99.7|100|99.0|97.7|94.1|0.9|

Percent on 256 public [KairosQA](https://proceedings.mlr.press/v306/fabre26a.html) items per split adapted into historical updates and generated answers, equal weight across three splits. Current is 2022 and the new report is from 2025, with 2018 as archive. MU over UU in E was +42.97 points [15.62, 82.42], over VU +83.59 [77.34, 90.62], over UM +51.17 [31.64, 70.70]. With held-out wording those three advantages were 34.90, 78.91 and 38.28. All three splits meet the ordinary safeguards. The value-only effect is unstable across scale. VU trails UU by 40.62 points [−67.19, −8.20] at 7B but beats UU substantially at 1B. This rules out a simple additive story about seeing a correct answer in context.

Varying the timing of one-eighth matched reports yields E of 67.6, 97.9, 90.8 and 95.2 for first, spread, quota and last. Last minus first averages +27.60 [2.34, 65.62] and +20.83 [−0.39, 53.12] on held-out wording. Spread is 2.73 above last on average at 7B. The mean predictions in 167 hold. These are repeated development items and the timing controls can differ in which subjects were paired. [168](168_pairtime_pre.md) fixes this possible cause.
