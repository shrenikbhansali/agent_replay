# Two sources of old names in new calls

22 December 2026, 12:04 UTC. [Design](959_pre.md) · [input construction and grading](../src/cross959.py) · [first three models](../results/program/959/three.json), CPU 7880099. Same ten-service development panel as [945](945_pre.md). First history only. OLMo 3 7B, Granite 8B, OLMo 2 7B. Held-out v2 and v3 menus. No practice phase after historical acquisition for this comparison.

Two learners acquire the same sequence of services with aligned historical names in v0 (H0) or v1 (H1). Change the language of demonstrations during deployment independently, leaving the rest of each current prompt fixed. For any answer let z be the indicator for including at least one requested field's uniquely v0 name minus the corresponding indicator for v1. Both indicators can equal one, so this is not a categorical prediction. The learning contrast is half the H0 minus H1 difference of z, averaged over display languages. The display contrast is half the E0 minus E1 difference, averaged over learners. Each has units of percentage points of using the corresponding label, net of movement in the other direction. The marker needs a parsed answer. It does not require the value or method to be correct. Use whole-dialogue intervals with both learners and all displays kept together.

| Contrast | Mean [95% interval], pp | OLMo 3 7B | Granite 8B | OLMo 2 7B |
|---|---:|---:|---:|---:|
| Learning, no demonstrations F |28.74 [26.65, 30.87]|3.15|50.48|32.60|
| Learning, historical demonstrations E |27.95 [26.60, 29.29]|12.23|50.48|21.13|
| Change only E's language |58.52 [56.52, 60.47]|61.95|41.99|71.61|
| Learning with E, marker must be absent from prompt |15.46 [14.43, 16.52]|4.18|29.32|12.88|

The last row uses an exact identifier scan for each label on the fixed prompt. It counts any requested historical key that was absent from that prompt. It cannot be produced by copying an exact string from the rendered examples. It does not isolate a parameter-level mechanism. Old **method** names have a much smaller history effect on F at +0.59 [0.34, 0.86], which rises to +9.70 [8.70, 10.72] on E. Display language on E changes method preference by +53.47 [50.59, 56.32]. Historical H1 was itself harder than H0, −3.29 pp D and −1.55 pp L, and v0 and v1 are different human-written representations, including the method descriptions in acquisition.

| Current prompt | Direct (%) | Recognized after mapping three vocabularies (%) |
|---|---:|---:|
| Menu alone F |31.71|54.00|
| Historical examples in the learned language |5.48|69.41|
| Same examples in the other historical language |7.92|64.95|
| Same examples in the current language |53.15|63.84|

**A familiar obsolete example can help and hurt the same learner.** Relative to the other obsolete spelling, familiarity lowers exact call accuracy by 2.44 [1.83, 3.06] points, but raises oracle-recovered success by 4.45 [3.19, 5.72]. Relative to F these differences are −26.23 [−28.80, −23.72] and +15.41 [13.36, 17.48]. The metric rewrites recognized names and leaves all values untouched. It does not observe the model's internal intent. Translated demonstrations are a strong cheap intervention given a map. This motivates asking whether a model can use historically useful context without emitting obsolete identifiers. Cold controls and varied histories are needed to test how much of the effect training introduced.
