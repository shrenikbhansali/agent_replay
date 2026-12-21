# Reading programs against instructions

Use one review book and its matching blank CSV. Work independently and in order. For each side, evaluate the candidate against the stated schema, constraints and request. Imagine any data that satisfy them, including entities with empty histories, different counts at exact thresholds, and events stored out of temporal order. Treat an extra or duplicate ID as wrong. A different SQL formulation is fine when it yields the intended result for all allowed states.

Choose one primary label per candidate. If several issues interact, choose the earliest applicable failure in the following order. A syntactic failure is always separate from a wrong interpretation. Record other issues briefly in the rationale. Use examples of distinguishing data when useful. Do not guess the origin of a candidate.

| Code | Criterion |
|---|---|
| absent | No submitted program. |
| invalid | A program was submitted but cannot run as SQLite, or addresses a nonexistent object. |
| ambiguous | The instruction permits competing readings which would change this assessment. Explain both. |
| correct | Meets the entire request. |
| argument | Wrong output entity, attribute, argument role, join or relation binding. |
| exception | Misses, incorrectly grants or wrongly scopes an exception or override. |
| temporal | A date boundary, temporal sequence, first or last event, or window is wrong. |
| negation | A negation is missing or added, with the scope otherwise sound. |
| scope | Universal versus existential, at-least-one witness, vacuity, set scope or dependent conditions differ. |
| aggregate | Wrong count, group, duplicate handling, order, threshold comparison, sum or other aggregate. |
| prerequisite | Misses a required action or precondition that fits none of the preceding categories. |
| other | A definite error outside the taxonomy. Explain it. |
| unsure | Unable to settle correctness. State the source of uncertainty. |

For each side, fill in a label and a short plain-text rationale. Keep the supplied row identifiers. Do not reveal or exchange initial judgments between reviewers. Treat blank or incomplete items as unfinished. Uncertainty and disagreement are measurements. A single failed test or a correct result on a single example is insufficient to justify a general claim of correctness. Do not run submitted code outside a bounded evaluation environment. The two sides may be identical. Mark each one independently.

