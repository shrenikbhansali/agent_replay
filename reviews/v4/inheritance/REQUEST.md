# Review the direction for Paper 1

Please advise on the strongest ambitious paper we can honestly aim for after the latest experiments. This is a direction review, separate from a blind manuscript score. You have the complete new numerical summary below and selected sections of the protected paper and protocols afterwards. The earlier manuscript does not yet contain the new results. The goal is a broad, surprising scientific contribution suitable for an ACL oral and potentially an Outstanding Paper.

## Original proposal

What do agents learn when both answers are correct? A collector can return the same correct final answers on every item yet supply different explanations to its student. Can we measure when this matters, predict consequential mistakes and intervene at the point of training credit? The original clean experiment controls even which single token gets credit. The ambitious extension would tie this mechanism to realistic collection, changing solver quality and training a better reader. We want evidence on ordinary problems in multiple benchmarks and at least two LM families, including consequences beyond copying. Retain the inference-time demonstration result as a second transmission route. All new experiments here are development only.

## New results, including failures

When a four-way numeric MATH vote chooses a number, we can select either its earliest or shortest explanation. We settle answer-class ties identically by a stable hash. Both rules solve the identical 779/1,300 training lists in both orders, yet one changes passing text on 691 reversals and the other on zero by construction. No students were trained on those two rules.

Instead, we measured a Mistral Small 24B teacher on each anonymous list and its full reversal without seeing grades. On Granite 3.3 8B proposals for MATH it solves 709 vs 713 of 1,300 lists on 650 training problems. It changes text on 1,069, including 572 distinct passing exchanges on 335 problems. In 555 exchanges it takes the earlier of the two chosen items in both views. On 456 all-pass lists changing order while preserving the mapping of candidate to numerical label changes 97.48% of choices, relabeling alone 15.24%. On TACO proposals by Qwen3-14B and OLMo 3.1 32B it solves 142 vs 135 of 384 lists, with 65 passing exchanges (44 earlier). On 70 all-pass code lists effects of numbering are appreciable. MATH verifies only final numeric boxes. TACO checks held-out executions.

We retained every passing teacher choice, 1,422 for MATH and 277 for TACO. In aligned histories the target goes with the display that elicited it. In crossed histories exchange those two observed target texts when distinct and both pass. All other cases fixed. Identical targets, initialization, prompt multiset, step-wise target tokens and training budget within seed. This changes the whole input-to-target assignment, without isolating the pivotal token. Three paired LoRA seeds in each domain and student, 24 total fits. New development evaluation on 384 questions per domain, from disjoint groups of the train splits. Four Granite candidates originally. In upgraded views put a pair of Phi-4 and Gemma 4 12B proposals first or last alongside two retained Granite proposals. The pair is better by 22.01 and 23.31 pp respectively, averaged over its two members versus the retained pair. Fixed 512-token cap, truncations fail. Cap rates vary greatly, up to 251/384 Gemma code proposals. No selection of problems by outcomes.

The prespecified prediction was a positive effect I = (front minus back accuracy) aligned minus (front minus back accuracy) crossed. Required ≥5 pp, each seed positive and one-sided problem-by-seed bootstrap lower bound at .05/4 above zero in both students for a domain. Both domains failed. In the table the interval is descriptive 95%, the next column is the adjusted lower bound. Contributions from exact correct copies and other correct strings sum to I. All numbers in points.

| Panel | I [95%] | Lower | Seeds | Copy / other | I where pair grades differ |
|---|---:|---:|---|---|---:|
| MATH Qwen3-8B | 1.91 [−1.74,5.56] | −2.26 | 3.65,1.56,0.52 | 4.25 / −2.34 | 9.01 |
| MATH OLMo 3 7B | 3.82 [0.52,7.55] | 0.09 | 5.73,2.34,3.39 | 7.12 / −3.30 | 10.81 |
| TACO Qwen | 4.86 [−2.43,12.76] | −3.65 | −2.86,4.95,12.50 | 5.47 / −0.61 | 10.13 |
| TACO OLMo | 6.77 [0.17,14.58] | −0.78 | 0.52,5.73,14.06 | 7.38 / −0.61 | 14.77 |

The last column is diagnostic on 148 MATH or 158 TACO problems. Opposing effects on new strings can arise mechanically when copying replaces generation. Copy match is a surface criterion, not an internal mechanism.

| Panel | Upgraded mean, base / aligned / crossed | No proposals, base / aligned / crossed |
|---|---|---|
| MATH Qwen | 68.88 / 74.74 / 70.40 | 76.30 / 43.23 / 19.10 |
| MATH OLMo | 77.60 / 76.30 / 75.78 | 71.35 / 67.36 / 66.93 |
| TACO Qwen | 35.81 / 31.73 / 32.77 | 21.61 / 17.88 / 16.67 |
| TACO OLMo | 31.38 / 28.56 / 29.34 | 16.41 / 15.28 / 16.49 |

A numeric vote scores 297/384 on upgraded MATH against a pure selection ceiling of 302. On TACO public execution gets 44.14% with anonymous display priority or 170/384 with retrospective source priority against 185 selectable. The readers get 0.13–1.04 points from recovering problems with no passing proposal after aligned training, versus 1.69–4.17 before. In unaided math some Qwen histories echo the instruction. A different prompt is used from the assisted condition. This is post hoc and could reflect a formatting failure or ordinary SFT degradation. No evidence yet of loss of competence. An auxiliary functional composition task predicting a mixed program rather than copying a whole source missed its preregistered direction on three new seeds (Qwen −0.69 pp [−4.17,2.60], OLMo −2.00 [−3.91,0.00]). Earlier sole-pass screens stopped below their support minima. A separate historical GenSelect pilot independently changes credit at split tokens and elsewhere. Its first OLMo endpoint contrast is 56.83 pp on 139 previously selected multiway cases. The full comparison is still running.

## Choices under consideration

A. Keep the original one-token identification as the backbone and add the measured teacher exposure, negative full-traffic boundary, and mechanism test on public lists. Seek a forecast of where corrective changes matter on fresh data.

B. Test whether verified imitation changes when a model solves independently, copies or ignores advice. Predict the errors when useful advice is removed, absent or all wrong. Separate prompt echo and format change from competence using the saved adapters, matched prompts, fresh problems, controlled advice availability and content-sensitive behavioral tests. Compare matched instruction-only, redraw, shuffle, no-advice rehearsal and a principled intervention. Aim to retain unaided performance and improve use of good advice at matched compute. This idea follows the evidence above and could fail.

C. Use the old inference demonstration finding to test inheritance of specific errors through chains of correct demonstrations on actual public tasks, holding exposure and all solution strings fixed. Require predicted mistakes on outputs absent from the context and compare to simple selection plus execution. A stronger alternative you devise is welcome.

## Your task

Give an independent direction review in 900–1,500 words. Identify the best exact claim today and the strongest competing explanation. Rank or replace these directions. Specify a single decisive, feasible next experiment and its controls, estimand, baselines, falsifier, sample or power, and stop rule. Explain what would be needed beyond it. Assess oral and Outstanding Paper potential separately for the current evidence and for success of your proposed campaign. Be frank about whether you would nominate it and why. Address originality versus ordinary position bias, SFT copying, prompt failure or solver preference. Tell us what to keep from the protected draft and how to handle every negative. No hypothetical score presented as a blind manuscript review.
