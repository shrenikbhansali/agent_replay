# 1206 · Would the same model copy either of two contradictory proposals?

[Question](1206_pre.md) · [Paired SQL runs](1200_both.md) · [Analysis](../src/switch1206.py) · [Aggregate results](../results/program/1206/sql_primary.json)

When a student returns the same query as a proposal, it might have done so independently. For each fixed student and question we compared two deployments that differ only in which proposal appears. On 301 Spider and 82 BIRD questions, exactly one proposal passes the reference check. Matching both proposed texts on their respective deployments therefore requires changing the output with the proposal. No question in this subset has a missing proposal. This comparison reuses existing predictions without selecting the deployment on the basis of its grade.

### Both responses on the same question

Students learned from two correct programs per training question across complementary fits. At zero exchanges the proposed text and the target always agree. At 298 exchanges, some targets differ. The first outcome is literal copying of **each** proposal when it appears. The next two columns concern execution correctness, independent of wording. Values are percentages on the discordant cases, averaged over the two complementary fits at one seed.

| Dataset | Student | Copy both, 0 → 298 | Solve both, 0 → 298 | Fail both, 0 → 298 | Change in copying both, pp |
|---|---|---:|---:|---:|---:|
| Spider | Qwen3-8B | 99.00 → 40.03 | 0.00 → 41.36 | 0.00 → 1.83 | −58.97 [−64.18, −53.66] |
| Spider | OLMo 3 7B | 97.51 → 20.60 | 1.00 → 26.08 | 0.00 → 16.45 | −76.91 [−81.56, −72.14] |
| BIRD | Qwen3-8B | 98.78 → 34.15 | 0.00 → 38.41 | 0.00 → 1.22 | −64.63 [−77.06, −51.97] |
| BIRD | OLMo 3 7B | 93.90 → 18.90 | 0.00 → 7.32 | 4.88 → 35.98 | −75.00 [−84.09, −64.38] |

On the 177 Spider cases where both proposals execute, copying both falls from 100% to 54.52% on Qwen and from 99.44% to 25.42% on OLMo. On the 35 such BIRD cases the corresponding changes are 100% to 52.86% and 94.29% to 21.43%. This rules out missing output or syntax failure as a complete explanation of the response to pairing.

**Independence can come at a cost.** On BIRD the Qwen student responds correctly to both alternatives on 38.41% after the exchange, up from zero. For OLMo the larger change is the increase in failing both, +31.10 pp [20.00, 44.37]. Either student can copy less. What it does instead depends on what the student can do with the request.

The subsets use the two proponents' performance on the evaluation database. This is a retrospective diagnostic, conditional on disagreement, with 10,000 paired database draws within each subset. These are the same development results as in 1200 and 1201. The task-level effect for all requests remains the primary performance measure. Reproduce the diagnostic with `python src/switch1206.py primary` and the checked proposal archives.
