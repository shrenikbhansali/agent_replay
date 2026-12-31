# What changes when judges see the benchmark extraction?

Exploratory intervention on the five [fixed tasks](rank2_direct_five.md). Written after the grade replays, strategy 6 and review of upstream extractors, before any of the direct five-task judge logits or the agreement screen. The new direct judges are frozen there. Earlier reward scores and the archive are inspected. This study cannot provide independent replication.

## Rendering

Keep the question, generation, system, order, linked split and acceptance bit unchanged. Use the exact archived string *prediction* in place of the response. No dropping examples. Use the empty string for whitespace-only fields and for the KOR-Bench failure sentinel NULL. No other trimming, normalization or reformatting. Leave attempts to explain inside the extraction as they are. Measure residual length and disagreement with the full text. See the [source audit](../rank2/rbench_methods.md). The pinned task code returns the extractor output before grading, without the reference. KOR uses task identifiers and rule metadata and can preserve brackets. Some fallback extractions include substantial traces. This contrasts two available representations. It cannot identify author recognition, style, reasoning, semantic correctness or the value of simply hiding identities.

Render both with the identical frozen goal, token budget, verdict logits, clipping schedule, and no access to golds. Deduplicate exact rendered inputs. On both use historical priority to break raw ties. Adjust each representation independently with the fixed nonnegative slope and historical mean in rank2/menu.py offsets. An adjusted answer need not tie its equivalent. Supply exact plurality and historical-mean-weighted plurality controls within the menu, ignoring missing strings, using the highest-priority representative on ties and the historical leader on total failure. Report a validity-only leader that takes the first nonempty extraction and falls back to the leader. Pool full judge logits within an exact nonempty class by mean as a separate control, prior to applying offsets, computed afresh at each width. No oracle filtering.

## Screen and decision

For each assessment question consider every pair of distinct systems with unequal historical means (tolerance 1e-12), same **nonempty** extraction, all 20 generators. Check actual archived acceptance equality. Report violations and missing/long extraction fractions. On each judge record how often the historically stronger generator has the higher full score (half credit for ties). Average within question then renormalize original question weights over eligible questions, then equally across the four existing reward judges and five tasks. Report paired 95% linked question bootstrap percentile intervals, conditional on history, as in the expansion study. Also restrict to differing full responses, equal observed acceptance, and short extractions (at most 128 characters) as separate diagnostics. Check whether length alone has a similar preference. Any grade discordance blocks the claim that equality implies identical grades in that task. Historical quality uses historical grades, so this is not a grade-free test.

If the upper bound on the pooled preference is at most 55%, or any task has fewer than 30 eligible questions, drop additional inference on the extraction unless justified in a separately timestamped study. The full direct sensitivity and agreement screen remain. Preference within equivalent pairs alone says nothing about whether preference hurts final selection. New coverage is also not an upper bound on improvement from menu expansion, since a new answer can repair errors where an existing answer was already acceptable.

## Paired intervention if the screen passes

Use all three instruction judges equally by utility, maintain the original five-task averaging, report all judges, tasks and paired differences with the same linked draws. Hold score inputs separate from policy evaluation until all scheduled scores are verified. Evaluation order for scientific interest, with a positive lower endpoint of the two-sided 95% interval required at every step for a strong result:

1. Adjusted extraction improves over adjusted full at four historical systems.
2. Adjusted extraction at four beats the historical leader, both votes, the validity-only policy and pooled full-score adjusted selection at four.
3. At twenty the item association component improves over adjusted full.
4. Adjusted extraction improves from four to twenty.

Also show unadjusted results, repairs, damage, generator exposure and all results on the common subset without clipping. Inspect average equivalent-pair preference on the direct full scores. Keep the original comparison even for poor parses. No additional hypothesis promoted if the sequence fails. This retrospective experiment cannot establish that solving from scratch is inferior. If steps 1 and 2 survive, explicitly test direct solution before claiming a deployable advantage. Additional solver output would require a protocol for safely assigning a comparable grade. No untrusted evaluation code will be executed.
