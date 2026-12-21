# The same training exposures leave different skills available without help

21 December 2026, 02:28 UTC · [Prespecified contrasts](833_pre.md) · [Audit](833_checks.md) · [Four displays](../src/couple833.py) · [Scorer](../src/score835.py) · [Where the effect comes from](849_identity.md)

**Every practice record got the list once and exactly the same two demonstrations once per update.** When they appeared together in replay, OLMo 2 7B later made 53.99% correct calls unaided on the corresponding tools. When they appeared in separate presentations, it made 27.08%. With both forms of help at evaluation it made 50.00% under either history. Matching rates of access to the individual sources hid a difference of 26.91 points [16.26, 38.08] in what the agent could do without either.

## The comparison

After common introduction, for each earlier API either show its replayed requests (i) once with both sources, once with neither, or (ii) with exactly one source on each of the two presentations. Keep both in one optimizer step. Within each step there are four prompts of each kind, in every history. The instruction, request, demonstrations, targets and positions of demonstrations are identical. Across a record's two presentations the token multiset is equal. The difference is which *one* of them gets the list. The learner receives no extra marker.

We assign opposite options to paired skills and exchange the assignments in two copies of the experiment. Each difference compares the same requests from the same APIs with the same deployment prompts. Six complementary fits give three assignment pairs. There is also a balanced history, B, which alternates the association within each earlier record on successive uses in a release. No evaluation label enters that policy.

| Learner and practice | Neither | List only | Examples only | Both |
|---|---:|---:|---:|---:|
| 7B, together | 53.99 | 37.09 | 50.93 | 50.00 |
| 7B, separate | 27.08 | 49.94 | 51.10 | 50.00 |
| 7B, alternating B | 51.04 | 49.65 | 53.65 | 50.69 |
| 1B, together | 45.25 | 31.02 | 45.25 | 46.30 |
| 1B, separate | 16.49 | 46.82 | 44.04 | 45.66 |
| 1B, alternating B | 41.67 | 40.10 | 46.53 | 46.70 |

Rows labelled together and separate are estimates for skills assigned that way. They each pool assignments across entire trained agents. Applying this particular row to every skill simultaneously is a different training algorithm. The first two rows describe a tradeoff. When no examples are available, the list alone favors separate rehearsal by 12.85 points at 7B. Once examples are present, list order and availability require their own tests. The 0.00 difference with both forms of help refers to the *mean*, and does not assert identical generations or a population equivalence test.

## Primary test and intervals

At evaluation, show all four displays to every model. A match means the display is one of the two the skill received in replay. Average accuracy on matches minus mismatches. This equals one fourth of the change in the list-by-example interaction. Only the analysis uses the reference API to define agreement.

| Model | Match | Conflict | Difference in exact calls (pp) | API selection (pp) | Valid output (pp) |
|---|---:|---:|---:|---:|---:|
| [7B](../results/program/835/olmo7/123/effects.csv) | 51.26 | 41.28 | 9.98 [6.29, 13.47] | 14.58 [9.78, 19.40] | −0.03 [−0.13, 0.03] |
| [1B](../results/program/835/olmo1/123/effects.csv) | 45.60 | 34.61 | 11.00 [7.16, 14.60] | 19.26 [14.45, 24.13] | 0.16 [−0.01, 0.36] |

The three 7B assignments give 10.98, 8.42 and 10.55 points. At 1B they give 11.28, 10.07 and 11.63. At each size 15 of the 18 skill pairs average positive. Across the 113 earlier requests with new nonempty calls, the estimates are +6.82 and +7.56 respectively, with represented APIs weighted equally. The 576 paired requests, 36 APIs, 18 pairs, release order and initialization have already been used for exploration. The intervals resample pairs within each of three original release groups with all conditions for a pair kept together. They condition on the trained learners. They do not count repeated evaluations of the same request as independent tasks.

## What a deployable policy can get

Average the four displays equally, with no information about a query's true API. For the 36 paired APIs, the [7B alternating policy](../results/program/835/olmo7/123/means.csv) reaches 51.26% versus a mean of 46.27% for the six fixed histories. Its least favorable common display scores 49.65%, compared with a mean of 40.28% for the respective minima of the six fixed histories. [At 1B](../results/program/835/olmo1/123/means.csv) the averages are 43.75 and 40.10, and the corresponding minima 40.10 and 30.87. The minima are descriptive and selected on these data. Equal exposure to the four displays at deployment is a stress test. A strong method claim also requires ordinary randomized rehearsal, independent initializations, more natural policies, and fresh tasks.

The [fixed-token test](841_pre.md) asks whether dependence can survive replacing list removal with a permutation. The [one-skill test](845_pre.md) separates the direct effects of changing that skill's rehearsal from responses to other skills changing at the same time. Both address alternative explanations for a result originally found by manipulating groups of skills together.
