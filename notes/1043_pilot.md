# Two real state updates in one prompt

[Construction](1043_pre.md) · [case census](../results/program/1043/pairs.json) · [first learner](../results/program/1043/o37.json) · [two learners](../results/program/1043/two.json). CPU 7883191, 7883372 and 7883411. Development. We interleave two actual state updates, matched within service, with synthetic case identifiers at a decision point. The two prior states and two newest exchanges are exactly those seen in the two separate records. The four orders require the identical answer for a given requested case. The evaluation has 700 questions from 350 disjoint pairs of human-authored training dialogues, 500 from 981 Natural and 200 from 981 A in their original worlds and vocabulary. The new interleaving is constructed.

| Acquired model | Both first | Prior first | Message first | Both second | All four | Sort both lists | Isolate case |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 49.71 | 36.57 | 38.57 | 34.57 | 18.00 | 43.71 | 59.57 |
| Granite 8B | 40.86 | 18.86 | 22.29 | 25.43 | 8.43 | 34.86 | 67.43 |

Single-call success is 37.64 when the lists agree and 29.07 under disagreement, a gap of **8.57 [6.89, 10.18]**. Correct on both calls is 15.57 and 11.64. Only 3.14% of pairs get all eight interleaved questions right. With explicit IDs the operator can supply only the matching state and dialogue. Then 63.50% of actions and 41.86% of pairs are correct. This is the main practical baseline.

Of 661 cases with a detectable rival value absent from the active record and both dialogues, a wrong copy into the relevant field is seen on 2.00% under disagreement and 0.68% under agreement. The disagreement rate is 3.56% OLMo and 0.45% Granite. A matched value alone is not proof of literal copying. Whole-call failures are much more common than this specific error.

Practice has another 372 pairs. OLMo solved 1,096 and Granite 710 of 2,976 attempts each. They covered 415 and 320 requests, respectively. The share of position matches is 52.01% and 63.10%. The excess over independent placement with the same position frequencies per request is +0.33 and +7.37 points. Pooled over approvals the excess is +3.10 [1.98, 4.24]. [1044](1044_pre.md) tests the effect of changing that exposure on the same answers, with [specific input token checks](1044_token_check.md) verified on 7883371 and 7883412. Intervals keep each disjoint pair and both fits together.

## Third model

[Three fits](../results/program/1043/tri.json), CPU 7883563. Phi-4 is stronger than the first two. It achieves 61.21 with conflicting order, 62.21 matched, 70.29 isolated and 24.57 on all eight decisions per pair. Its excess agreement among approved displays is −0.17 points. The pooled excess over 3,594 approvals is +1.47 [0.80, 2.15]. Across models, matched minus conflicting order is +6.05 [4.86, 7.21]. A position-based failure can be highly model dependent.
