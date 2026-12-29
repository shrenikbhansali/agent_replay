# Can letters shown only to a judge change the errors a student computes?

**29 December 2026, 06:08 UTC. Follow-up experiment.** In the [shared shuffle protocol](v4_chooser.md), the first judge, Mistral Small 24B, selected the first position 95.1% of the time with A above B and 27.6% of the time with B above A. This observation motivates the intervention. No student of either chooser has been scored. OLMo 3.1 32B is the other previously specified primary judge. We retain both judges for this study regardless of the direction or magnitude of their preferences. This follow-up leaves the original AB comparison and its decision criteria intact.

## Change the judge prompt, never the student display

Use both displays, both ordinary letter assignments from the prior measurement, and the unmodified student training prompts. The judge sees two expressions solving a problem and must pick a letter. Each letter maps to a numerical trace that reaches the answer key. The student sees the problem and expressions, without any letters, decisions, teacher labels, comments, or model names. Every token gets full weight. Train on 5,088 GSM8K problems with the same order, seed, batch boundaries and optimizer in all arms. The judge sees only the original 1,139 ties with distinct traces.

AB denotes the two assigned traces for a question under A above B. BA is the corresponding pair under B above A. Each pair is indexed by the input order of the expressions. Partition the 1,139 ties into M and U before student training.

* M contains pairs on which AB and BA have the same per-question multiset of replies. On any change the assignments must be opposite bijections. Keep all unchanged questions.
* U contains the remaining pairs. Changing assignments here also changes the multiset.

Fit a two-by-two design. All arms present each question in both orders.

| Policy | M ties | U ties |
|---|---|---|
| AB | AB | AB |
| Match | BA | AB |
| Other | AB | BA |
| BA | BA | BA |

AB is the unmodified Shared fit from the paired experiment. BA gives every student the targets selected by the same judge under the other lettering. This full contrast is a deliberately ordinary intervention that can change both the pairing and the content of training replies. Match and Other separate changes on the two question sets. In particular, AB versus Match preserves every prompt and reply count per question and per update. Other versus BA does likewise. Neither requires a deterministic position rule. Only a real judge's chosen solution may be used. If any arm has exactly identical training tensors to another, record that identity and reuse those weights and outputs. Do not replace the prompt, alter the roster or discard ties for weak preferences.

## Predictions and tests

Let $b(X)$ be the signed fraction (always first minus always last) for the resulting pairing on the 1,139 ties. Define $d=b(AB)-b(BA)$ and $e=b(AB)-b(Match)=b(Other)-b(BA)$. Record the signs and magnitudes before scoring. A zero sign yields no evidence for a directed effect. For each of the same 924 conflicts, compute the difference in accuracy when the correct expression appears first versus second. Use the opposite orientation for the specific wrong number. Write $G$ for either average gap in points.

Primary total effect is $\operatorname{sign}(d)[G(AB)-G(BA)]/2$. Primary matched contribution is $\operatorname{sign}(e)[G(AB)-G(Match)+G(Other)-G(BA)]/4$. Give each raw gap, the two separate matched effects, and the analogous U contribution and interaction. Verify that the two contributions before sign adjustment sum to the raw total contrast. A substantial U component is possible. Average the two matched contrasts rather than selecting one post hoc.

Use 10,000 independent paired-fit and whole-question bootstrap resamples. For each endpoint give nominal intervals and adjust for 24 comparisons (two effects, two judges, two student families, three question sets). Require positive lower adjusted endpoints on both accuracy and specified mistake and positive accuracy effects in every fit. A two-writer statement for a judge requires two datasets per writer. Distinguish the total effect from evidence of transfer through identical reply counts. Give average and worst-order accuracy and all individual fits. A change in sensitivity need not improve average accuracy. A forced choice can reveal a letter preference without showing how the model would explain a decision.

## Staging

Run the new arms once for both judges and both writers after each corresponding assignment bank is certified. Use the first Shared student seed 188001. If at least one judge--writer combination gives positive estimates for both endpoints on either primary contrast with at least one above three points on two datasets, run every condition for both additional seeds 188002 and 188003. Include the original fits in the aggregate. If the original protocol would otherwise stop after one fit, keep its analysis at one for that study and fit the additional Shared arm only for this follow-up. Never reinterpret the resulting study as a fresh replication of the original. Training and evaluation remain restricted to the original arithmetic task.
