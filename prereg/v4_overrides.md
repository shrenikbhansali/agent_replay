# When does a reader give up a solution it can produce alone?

27 December 2026. Exploratory analysis with prior hypotheses from the two reviews. Aggregate accuracy, writer slot effects and [the earlier transition partition](v4_writers.md) are known. Use only archived BIRD 934, Python 221 and TabMWP 350 development grades. Every score here is a behavioral comparison of two or three different prompts. No claim about internally knowing an answer or retaining a representation follows from a probe.

## Primary question

For each solver lineup and single training checkpoint, fix the case of exactly one passing proposal. Query the *same* writer without assistance and with the two possible presentations. An override in the expected direction requires all of the following.

1. The writer succeeds without proposals.
2. It succeeds when the sole passing proposal occupies the slot favored during training.
3. It fails when that proposal moves to the other slot while the problem and both proposed answers stay fixed.

Count reversals of the last two conditions as well. Subtract the reverse count. Use First and Last with the two original and changed lineups for SQL and Python, and the opposed stress histories on TabMWP with Phi-4 and Granite. Define the favored position by the training target before inspecting the question's outcomes. Report the entire population, the fraction of conflicts solved unaided, the two directional counts and their difference. Use the full denominator for additive effects. Decompose the ordinary conflict gap into cases with and without an unaided success, holding task and checkpoint fixed. Repeat on the intersection solved unaided by both trained histories and on the fixed base reader's unaided successes. A fixed base event is independent of the trained history, but observing the base solve does not establish that the trained reader can still do so.

On Python count exact copies, and on TabMWP give both exact text matches and number matches to the failed proposal. No SQL copy assertion from a grade alone. Break down with paired database, contest or grade/title and seed resampling, 10,000 draws. Keep per-seed counts. Do not count histories or orders as independent questions.

## Separate counterexample

For TabMWP compare the archived Logged and Redraw writers at the capped and ordinary training regimes. Both orders contribute to every item. Decompose Redraw minus Logged into four cells given by both unaided outcomes. Distinguish joint successes from changes in the ability to solve the problem unaided. Attribute lost successes to matching the unaccepted proposal's number only where the proposals disagree in grade. Report how often the wrong proposal is shorter. This is a retrospective partition of an already known failure. Ability and proposal length are both entangled with other factors. A separate fixed-output experiment is necessary before attributing an effect to presentation.
