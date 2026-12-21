# Read the updated model again

22:11 UTC on 15 December. 7777054 verified 60 distinct histories and 9,600 combinations on 445,893,970 real input tokens. No difference between the original saved decisions and the reloaded model on the check prompts. 30 H100 and 30 H200 jobs, 7,156 GPU seconds charged. [Protocol](144_recovery_pre.md), [decisions](../results/cl/recovery_olmo1/means.csv), [key recovery](../results/cl/recovery_olmo1/key_means.csv), [paired runs](../results/cl/recovery_olmo1/diff.csv), [timing](../results/cl/recovery_olmo1/age_means.csv). Pilot subset in 7775708. Use OLMo 2 1B, new requests, three split means after Unrelated plus prior-service rehearsal. All rates in percent. All except Native hard-wire the explicit instruction on review by returning the current blank answer. Calls count the maximum for a single live decision including blank if needed.

| Decoder | Calls | CLINC F | R | J | BANKING F | R | J |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native |1|48.3|94.4|45.9|37.9|93.4|35.4|
| Direct, review rule |1|48.3|94.8|46.5|37.9|93.9|36.4|
| [CAD](https://arxiv.org/abs/2305.14739) |2|61.7|89.2|57.8|49.3|88.1|45.4|
| [AdaCAD](https://aclanthology.org/2025.naacl-long.581/) |2|52.1|94.4|50.0|40.6|93.6|39.0|
| [ARR](https://arxiv.org/abs/2606.10298) |2|8.9|95.4|7.5|9.7|94.4|8.5|
| One rotation |3|73.6|89.8|67.8|71.2|87.3|64.3|
| Two rotations |4|74.7|90.2|68.8|72.8|88.3|65.9|
| Three probe inversion |4|74.5|89.6|68.3|72.6|87.7|65.4|
| Nine probe inversion |10|74.8|89.9|68.8|76.1|87.9|68.5|
| Three probe probability correlation |4|66.7|90.1|60.7|56.0|90.9|50.6|
| Lexical |1|47.4|88.3|43.1|50.3|90.3|46.5|

Adaptations to the allowed three actions and negative calibration pool, no claim of reproducing the cited papers' benchmarks. The score gate needs 256 known negatives. Using training negatives instead gives 68.5/65.4 J for three probe inversion. The older fixed probability rule yields 45.2/34.9. Among the full exploratory grid max score rather than gap gives 69.3% J with nine probes on CLINC. Using training calibration and nine probes gives 68.8 on BANKING.

* On CLINC/BANKING the unthresholded three-probe key estimates achieve 86.8/84.5% on matched inputs and 77.1/76.2% when the edited output is the stale default. On Blank, 92.0/91.8. The corresponding lexical comparator gets 73.7/82.4% overall and 59.6/73.7% among stale. Actual gains over lexical are modest in the latter BANKING subset.
* Relative to Direct the changes in F,R,J are +26.2 [22.1,29.1], −5.2 [−6.5,−4.0], +21.8 [18.3,24.6] for CLINC and +34.7 [19.7,47.6], −6.2 [−7.4,−5.3], +29.0 [14.3,42.3] for BANKING. Ranges are extrema of paired split differences. A simpler rotation (cf. [PriDe](https://arxiv.org/abs/2309.03882), [PACT](https://arxiv.org/abs/2609.35865)) is at least as effective at restoring *actions*. The ≥3 J prediction against all controls fails. Code assignment identifies individual keys even when several point to the same action. That use needs its own validation.
* Earliest minus latest F is −24.3/−27.0 directly, −19.1/−17.7 with three-probe inversion. Key identification shifts just −2.75/−2.90. A downstream threshold can still turn weak confidence into the wrong action.
* Blank already has 67.5/67.3 J and the same intervention yields 65.5/68.2. Mixed, 81.9 on BANKING, falls to 81.0. A selective policy is necessary if trained readers vary. Do not promise uniform gains.
