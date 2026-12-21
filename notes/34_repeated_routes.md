# Can a model consolidate routing without losing future edits?

Return to track A after 09–11 and 13–17. At the simple threshold task, varying only the nongoverning history during repeated practice was actively harmful. The ordinary fixed versus varied contrast did not explain it. Here test whether a similar effect survives on human requests with many meanings and different editions of a policy table. The human utterances and intent labels come from CLINC and BANKING77. Tables, history and display changes are simulated.

## Design

Parent warm reader is the observed one-label, one-epoch normal display model from 13. No same-task gradient changes between edits at evaluation. Stage two revisits the training utterances under a single deployed policy per catalog. We are studying repeated practice on these customers. No new test utterances are used in training. Start each branch with the same warm adapter and fresh AdamW. Each of 512 updates uses the same 16 training utterances per branch (8192 distinct items) and a stable action per utterance from this policy. Each branch sees the same short no-table prompt on every utterance. Compare its stable test accuracy without a table, and its flexibility after a table is supplied. A paired table prompt has these treatments.

* same uses the deployed table in both columns.
* decoy replaces the nongoverning column with a random other policy. The answer is unchanged.
* rename chooses a fresh global permutation of all three queue names and applies it to both entries and the response in the decoy example. Only one stored stable action, no new labeling.
* replay uses the original observed table, branch and action from the first phase. It has the earlier logged answer, which must have been retained or regenerated.
* fresh draws new governing and nongoverning assignments and looks up the true intent to label them. Charge one extra request for a target action per utterance.
* separate fits only the short view. On an explicit change the system can switch back to the frozen warm model. Compare both the raw trained model and this two-adapter solution. This arm is cheaper and does not get an equal amount of text.

The structural control is the frozen partial-label intent parser plus editable external tables. No advantage is attributed to a model without cost evidence against it. Roles preserve review vs new and pending. All three queues occur almost equally often in a catalog. Use a global cyclic rename at evaluation versus the same count of changed intent rows and the same new table histogram, with members of each old queue split between destinations. A third edit swaps two individual entries, leaving most actions invariant. Also retest the pre-practice random-table split to check for forgetting. Every branch receives identical tables and text at evaluation. Save decisions per utterance at 0,256,512 updates. Frozen models at 0 only need one evaluation per parent. Check original model probabilities on the first test slice before continuing. Fresh cache and no evaluation updates.

## Forecast

Primary contrast is 512 decoy vs same on the split changed-pair F, conditional on blind and explicit stable scores ≥85% in both, within 3 points between arms. Predict decoy loses at least 15 points versus same as in 10, and rename recovers at least 10 points vs decoy on a global rename. A failure of stable competence, insufficient matching or a null gap rejects this specific prediction. Also expect a possible shortfall of rename on splits compared with fresh, because consistent permutation of the classes supplies no evidence about how a previously merged group should be split. No theorem forces an actual trained model to forget the capability it initially has. Examine R on sparse edits, edit sensitivity, changes in directions, default cutoff, examples seen and test token costs. A stored controller may be the better method.

Use OLMo 2 1B attention rank 8 seed 11 first on both collections and all six arms. Expand unchanged to 23,47 if viable; 7B and Smol as family/scale trials if warranted. One H100 or H200 per independent branch up to 25 minutes at 1B. Existing 72 GPU-hour session limit, up to 8 occupied GPU lanes. No blind cost or success claims before comparison. Record hypothesis failures.
2026-12-15T04:53:00+00:00
