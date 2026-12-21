# Checks before comparing household agents

20 December 2026, 23:08 UTC · [Design](783_pre.md) · [Input construction](../src/house783.py) · [One-step fit](../src/copy784.py) · [7B first curriculum](../results/program/783/olmo7/1.json) · [1B first curriculum](../results/program/783/olmo1/1.json)

The 7B and 1B preflight jobs 7855679 and 7855680 reconstructed all 15 transitions from the teaching source before scoring. Each copy practices 3,840 slots in 480 batches, with 35,078 target tokens. Counts agree across models. The actual position count includes padding and omits the last input position for each target. The last two columns count slots where any of the three retrieved calls gives the right procedure or the entire target.

| Copies | Input tokens | Positions processed | Procedure visible | Entire call visible |
|---|---:|---:|---:|---:|
| B, M, A, U, V | 1,823,457 | 1,881,399 | 1,832 | 518 |
| F | 1,960,064 | 2,018,456 | 3,664 | 1,036 |
| P | 1,960,064 | 2,016,231 | 1,701 | 88 |
| D | 1,686,850 | 1,744,409 | 0 | 0 |

The five mixed copies match the original VX inputs and answers **token by token**, in each minibatch of each update. They start from the identical adapter for that transition. The intervention affects loss on the incoming records. The matched random controls preserve the coefficient multiset per presentation. Reassignment changes the donor set of all 3,840 F slots, subject to exclusions. It changes the chance of seeing any correct skill or argument as well as literal copying. Both readings of the same teaching slot are eligible.

The [validation script](../src/proof787.py) checks the scoring programs using outcomes already available for other studies. An exact zero check on a floating-point reduction failed at 2.60 × 10⁻¹⁸ on job 7855739. We added a numerical tolerance and reran as 7855740. All comparisons matched, including 5,040 repeated household assessments, the room intervals and both BabyAI control tables with synthetic copies. These are software checks. The study outcomes come only from generated actions.

## Numerical repeatability

[Direct tensor comparison](../src/audit789.py) on job 7855909 compared the unweighted copies with the existing VX steps for [1B](../results/program/789/olmo1/1.json) and [7B](../results/program/789/olmo7/1.json) on order one. All starts, tokens, target counts, learning rates and padded counts match across the 160 steps per model. At 1B (H100 both times), the first two transitions reproduce all gradient norms, with one tensor element differing by 1.46 × 10⁻¹¹ on the second. Later transitions first diverge at steps 22, 18 and 19. Differences in the final adapter have norm at most 0.48% of the original update norm. At 7B the reference ran on an H200 and this repeat on an H100. First steps already differ in gradient norm. The Frobenius norm of the difference is 5.15–7.10% of the update norm across the five transitions, or 0.39–0.57% of full adapter norm. These ratios alone say little about task success.

Treat the prescribed comparisons between copies run on the same hardware class as primary. Use the original VX only to quantify numerical agreement. Estimate the effect on game success using identical prompts and common simulator verification. Check whether a second implementation on the same GPU exhibits a comparable departure and whether repeats on the original hardware improve agreement.
