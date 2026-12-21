# Skill transfer when menus count

20 December 2026 • [Design](579_pre.md) · [Mission and simulator audit](577_results.md) · [Verified deployments](../results/program/581/olmo7/demo/verified.json) · [All effects](../results/program/581/olmo7/demo/effects.csv) · [Bundle and level breakdown](../results/program/581/olmo7/demo/sections.csv)

We ran the six deployed states and both controls with the original BabyAI instruction, **paying for every list of available actions**. Each request for one command now takes two of the 50 external actions. Native reward determines success. These are 896 new training-source simulator layouts using the levels and task mixtures studied in AgentCL. Prior teaching, game IDs and adaptation differ from the published study. No policy updates occur during this test.

## Supervised history, OLMo 2 7B Instruct

Use draw 1 of the interleaved history. U learns with uniform replay. G prioritizes commands that still need work after the procedure and memory are installed. The two policies train on the same archive. In each row with aids, both the rule list and memory are present. The two controls are the authored procedure T and the hash action R. Twelve counts substantive commands only. The rightmost columns are per layout, including failures.

| State | Wins | Success % | By 12 % | Reward ×100 | Model calls | Action requests | Native moves | Valid commands % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T | 608 | 67.86 | 63.28 | 63.41 | 0 | 10.36 | 26.82 | 100 |
| R | 391 | 43.64 | 34.49 | 37.19 | 0 | 15.83 | 32.52 | 100 |
| Warm with aids | 584 | 65.18 | 59.82 | 60.33 | 8.18 | 10.86 | 28.16 | 99.36 |
| U with aids | 624 | 69.64 | 62.39 | 64.28 | 5.77 | 10.29 | 27.97 | 97.24 |
| G with aids | 625 | 69.75 | 62.95 | 64.63 | 8.43 | 10.21 | 26.03 | 92.73 |
| Warm weights | 576 | 64.29 | 57.48 | 59.37 | 11.22 | 11.22 | 25.99 | 99.28 |
| U weights | 623 | 69.53 | 62.28 | 64.33 | 10.23 | 10.23 | 26.46 | 93.33 |
| G weights | 632 | 70.54 | 63.73 | 65.28 | 10.08 | 10.08 | 25.65 | 93.13 |

Both learners improve over a warm agent. With aids, U gains 74 wins and loses 34, a net 4.46 points [2.34, 6.58]. G gains 69 wins and loses 28 for 4.58 [2.79, 6.36]. Both effects remain positive when clustering by level. **G wins once more than U in total**. The paired result is 29 gains and 28 losses, 0.11 points [−1.56, 1.67]. Across eight bundles of 112 games the differences in wins are +6, −2, +2, −5, 0, +2, +2, −4. The primary interval groups by seed and conditions on the trained state.

With the weights alone G leads U by 1.00 point [−0.67, 2.68]. The change in G's relative advantage from enabling the aids is −0.89 [−2.68, 0.89]. This test provides no strong reason to pay the additional replay scoring cost of G. Enabling the aids on U saves 4.46 model calls per goal and reduces input tokens from 2,511 to 1,405, with 34 rescued wins and 33 losses. **Reduced inference cost is the clearer contribution of the external state here.** Include the cost of retrieval, scoring, updating weights and learning procedures separately in any system comparison.

| Overlapping groups | Layouts | T | Warm with aids | U with aids | G with aids | U weights | G weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple sources | 224 | 195 | 193 | 202 | 199 | 198 | 199 |
| Dependent targets | 224 | 145 | 133 | 144 | 145 | 144 | 150 |
| Conventional | 320 | 237 | 237 | 261 | 252 | 258 | 258 |
| Complement | 288 | 137 | 133 | 143 | 147 | 143 | 142 |
| No successful demonstrations for the level | 128 | 0 | 0 | 12 | 11 | 9 | 6 |
| Mission affected by wrapper rewriting | 68 | 41 | 35 | 38 | 40 | 36 | 41 |

Each entry is the number of wins. The dependent and conventional streams share 160 layouts. The last two rows cut across those groups. The four levels lacking positive demonstrations are a small but useful test of generalization. We need controls for incidental successes and proximity to the training tasks before attributing those wins to explicit skill composition.

Reproduction uses [transfer579](../src/transfer579.py), [score581](../src/score581.py), and CPU job 7848497. A preparatory check on the fixed controls first failed to initialize the parser. The repaired check passed before any learned state was graded.

## Independent learning history, same 896 layouts

[Second receipt](../results/program/581/olmo7/own/verified.json) · [Paired estimates](../results/program/581/olmo7/own/effects.csv) · Job 7848704. The arms start at the same 535 demonstration-trained checkpoint, then update using successes earned through their own actions on three domains. They encounter the same evaluation games under the same query cost as above.

| State | Wins | Success % | Model calls |
|---|---:|---:|---:|
| Warm with aids | 584 | 65.18 | 8.18 |
| U with aids | 584 | 65.18 | 7.41 |
| G with aids | 602 | 67.19 | 7.56 |
| Warm weights | 576 | 64.29 | 11.22 |
| U weights | 598 | 66.74 | 10.63 |
| G weights | 608 | 67.86 | 10.22 |

G with aids gains 43 wins and loses 25 against U with aids. Its 2.01-point advantage has a paired seed interval [0.22, 3.79] and a level sensitivity [−0.56, 4.91]. Against the warm agent it gains 46 and loses 28. U swaps 44 wins in each direction against warm. Removing external support narrows the G versus U margin to 1.12 [−0.56, 2.79]. The estimated change in advantage from adding support is +0.89 [−0.89, 2.68].

The best independent weight-only state here ties the hand procedure. The supervised learners have higher success than their independent counterparts on this test. Each trained state contributes a single history. Learning from its own successes can help on these grid requests while reducing [the three-domain average on the learning path](570_results.md). Neither test measures the effect of one particular intermediate update on the other.
