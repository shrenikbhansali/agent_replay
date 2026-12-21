# Which changes are localized by design?

21 December 2026 · [Single-skill design](845_pre.md) · [Schedule generator](../src/local845.py) · [Plan verification 7858538](../logs/ed-loc845-7858538.log) · [Fixture 7858607](../logs/ed-dry848-7858607.log)

Each branch begins from the same release-three mixed checkpoint within a size. One optimizer step contains 16 presentations. We count a changed presentation when a prompt differs between the two versions of an intervention. Per branch there are 78 steps, 1,248 presentations, 415,770 input tokens and 20,388 target tokens. The release's 312 new examples each have two presentations and remain completely fixed.

| Change at release four | Pairs of branches per scale | Changed presentations per pair |
|---|---:|---:|
| No intervention | 2 | 0 |
| One API with eight replay occurrences | 21 | 16 |
| One API with nine replay occurrences | 16 | 18 |
| Simultaneous balanced assignment | 3 | 608 |

Both recorded sizes pass. The two records for the one unpaired API account for 16 presentations unchanged in the simultaneous interventions. Every simultaneous assignment matches the exact final-release schedule of 833 and switches all 36 paired APIs.

Every matrix row compares two real updates on one device. The [test program](../src/pure848.py) recovers synthetic own-skill effects of one, changes on one other API of 1/16, perfect prediction of the three simultaneous interventions by the diagonal in an own-only fixture and no gain from null comparisons. Additive and pure joint planted cases check the sign of the prediction and expose interaction residuals. No call scores are used for these checks.
