# A model readout for the database agent

December 17, 08:05 UTC. [Proposals](348_candidates_pre.md) · [Interpreter](349_execute_pre.md). Known so far are 1B completion lengths and parse counts. No outcome comparison.

Evaluate an OLMo yes/no readout on each executable proposal. The feature is the final token before the output projection. Supply the question, table and column names, SQL and resulting row and column counts, with no actual row values. Use the same model as the proposer. Retain each unique input once. Do not condition the readout on which procedure proposed the query. Do not ask this readout to credit agreement among procedures. These are potential responsibilities of the planner. The ranking policy may change its output rows later as in [335](335_structured_pre.md). The full model continues to generate proposals with its original parameters for now. Preserve relative action information and variation across requests. Include an outside action even when there is a single distinct answer. Never use oracle metadata to construct these features.

Log token counts for each proposal and cost with and without deduplication. Enforce the context limit. Store all arrays keyed by the original ids and retain the two output rows for verification. Proposals with failed tool execution are ineligible and get no verifier forward pass.
