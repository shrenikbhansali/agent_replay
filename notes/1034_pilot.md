# Pairing and initial training difficulty can move separately

[Design of measurements](1033_pre.md) · [linear constraints](1034_pre.md) · [two models](../results/program/1034/twomain.json) CPU 7882932 · [OLMo alone](../results/program/1034/o37.json) 7882844. Development after earlier results. All eligible records retain every cell of their support and their two individual source margins. The two members of each comparison have equal per-request histograms of weights. Training uses the same order, inputs, answer IDs, padding and step schedule. The scalar difficulty proxy is per-response cross-entropy on the *initial* approved target at the frozen acquired model. Later gradients and changing losses remain free to differ.

| Model and contrast | Active steps | Matched share change, pp | Mean step loss change, nats | Difference on X, pp |
|---|---:|---:|---:|---:|
| OLMo 3 7B, MoreConflict − MoreMatch | 71 of 146 | −14.53 | 0 | +0.41 |
| Granite 8B, MoreConflict − MoreMatch | 10 of 174 | −1.13 | 0 | −0.68 |
| OLMo 3 7B, Hard − Easy | 71 of 146 | 0 | +0.02708 | +2.88 |
| Granite 8B, Hard − Easy | 10 of 174 | 0 | +0.00196 | +3.15 |

Holding initial mean loss in every step, emphasizing disagreements changes X by −0.14 [−1.61, 1.35], C by −0.82 and D by −3.29. The Granite manipulation is weak because only ten steps contain at least two eligible requests. Holding the total matched mass per step instead, emphasizing harder examples changes X by +3.01 [1.50, 4.56], C +1.58 and D +0.75. X after name repair is unchanged. Hard beats the independent center on X by 2.67 [1.56, 3.82]. These are two different interventions. This result does not identify a proportion of the original T versus I effect explained by difficulty. It does challenge a simple account in which overall agreement determines the effect. Test whether the specific records made harder are the same ones that benefit from re-pairing.

## Verification detail

The original CPU check required exact equality even for scalar diagnostics formed by different host dot products. Six first checks rejected logs for this reason. Diagnostic CPUs 7882800–01 on two arms found exact weights and step hashes, with diagnostics diverging at roughly 10⁻¹⁷. The [replacement verifier](../src/verify1034.py) still requires exact equality of every other field **including all coefficients and the digest of the exact training grid with weights**. It independently derives only the average and maximum changes of initial step loss by compensated summation and requires agreement to absolute error below 10⁻¹² for both stored and recomputed statistics. Verified the four OLMo arms on CPUs 7882832–35 and two Granite arms on 7882918–19. The other two Granite arms passed the original verifier. No training jobs were repeated. Both original and replacement receipts are available. This exception is confined to those diagnostic reductions.

## Third fit

[OLMo 2 7B added](../results/program/1034/tri.json), CPU 7883617. Here 97 of 132 steps are active. Decreasing agreement by 15.33 points at unchanged initial loss has zero effect on X. Raising initial mean step loss by 0.08314 at fixed agreement instead reduces X by 1.78 points. Across three fits the effects are −0.09 [−1.28, 1.13] and +1.42 [0.14, 2.70]. The sign reversal on the stronger difficulty manipulation cautions against interpreting pooled dialogue intervals as a general law of how harder examples affect learning.
