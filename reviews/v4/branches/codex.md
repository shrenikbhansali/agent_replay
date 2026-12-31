# Decision memo: When does a later token matter?

**REVISE. Fund a bounded mechanism experiment, not a large training campaign.** There is a genuinely interesting hypothesis here, but the proposed evidence does not yet distinguish it from a substantially less interesting explanation.

## 1. Scientific upside

The protected paper already establishes the surprising result: changing credit at one decision can reverse subsequent errors despite opposing supervision throughout the continuation. Moving the intervention one token later reduces the predicted paired-error count from 456 distinct problems to two.

But in that comparison, moving one token later also eliminates the last competing continuation. The proposed study can separate those explanations.

The mathematical generalization itself is modest. Teacher forcing supplies the realized history; a prefix tree identifies remaining alternatives; counting successful leaves gives the conditional uniform next-token distribution. A learner acquiring a positional copying shortcut should receive particularly informative supervision wherever otherwise compatible candidates disagree. None of this guarantees comparable gradients, generalization to new mistakes, or that the learner distinguishes successful from unsuccessful competitors.

The 37.7% figure is a telescoping decomposition of signed position preference, not an estimate of learning influence. The 244 lists constitute 11.9% of the entire training sample. Neither tokenizer agreement nor additional branches provide independent replication.

**I would champion neither distinction today.** A successful controlled localization would make a good mechanism paper. I would champion an oral if a late decision reliably defeated opposing early credit on unseen tasks, with effects tracking experimentally relocated competition. For Outstanding Paper, I would additionally want a consequential discovery about real supervision that enables a demonstrably better training procedure.

## 2. The decisive experiment

**The principal confound is lexical competition masquerading as successful competition.** An adjacent non-split can be copied correctly from either slot; a split cannot. Even perfect depth matching would not resolve this.

I would construct one crossed experiment using executable Python lookup-table functions with explicitly specified finite input domains.

- Construct six equal-length proposals. Target \(T\) and alternative \(E\) always pass but diverge at an early unconstrained table entry \(r\).
- Candidates \(X,X'\) violate the required function only on potential input \(u\); \(Y,Y'\) do likewise on \(v\). Put those entries after a late unconstrained entry \(t\).
- All four contain the same competing digit and identical local context at \(t\). Exactly one of \(X,Y\) matches \(T\) through \(t-1\); the others diverge at \(r\). Counterbalance which candidate survives by exchanging earlier unconstrained digits.
- Cross that manipulation with whether the visible specification includes \(u\) or \(v\), never both. Thus the lexically surviving rival either passes or fails, while the target bytes, target step, candidate texts within specification twins, and number of successes remain fixed.

Reverse displays arranged as \(T,X,Y,Y',X',E\), counterbalancing inner pair locations. Every candidate moves, but reversal preserves each slot's grade.

Train four paired histories per seed on **all** variants: live versus failed rival as the intervention stratum, crossed with target-first versus target-last credit. Give every target token half its loss from each rendering except at \(t\) in the designated stratum, where one rendering supplies all the loss. Equalize intervention counts, target exposure, optimizer schedule and denominator. Match frozen per-rendering surprisal and rival logit margin, token frequency, depth, distance, formatting and tokenizer boundaries before fitting.

The failed-rival condition is the critical placebo: the same local copying opportunity exists. No verdicts enter the prompt. Verify separately that the model can interpret the domain restriction. Changing hidden tests alone, with identical inputs and supervision, cannot change learning.

On unseen executable conflicts, measure free-generation accuracy with the passing answer first versus last. Let \(C\) be half the difference in these order gaps between opposed training histories. The primary prediction is \(C_{\rm live}-C_{\rm failed}>0\), with positive late-only learning. Comparable, precisely estimated effects falsify success-specificity; both near zero undermine late leverage. Do not condition evaluation on generating the desired prefix.

## 3. Evidence needed on real data

Use the existing archive for implementation validation: 196 eligible decisions on 148 lists, only 67 lists satisfying every-split checks. Verify endpoint reproduction and that later-only routing changes no losses on the 509 single-split ties.

For the minimum real-data pilot, run one family with three paired seeds, exchanging the recorded solution with a passing rival first differing at the selected late step. Compare opposed display credit there versus the identical exchange at matched non-splits. Preserve all remaining supervision. Report coverage and unmatched cases.

Before expansion, collect independent grouped training and evaluation banks at natural prevalence, excluding all development cohorts. Prespecify the signed interaction, simulate precision using collection and fit variability, and replicate across Qwen and OLMo. Resample independent stems or databases, paired fits and independently acquired collections—not individual token decisions. Evaluate unseen proposers under both orders and unaided.

I would set a prospective three-point minimum worthwhile interaction. Stop expansion if its upper confidence bound falls below that threshold; inadequate precision is inconclusive. The historical 3.23-point Qwen gain and uncertain 0.83-point OLMo gain concern whole displays, not later decisions.

For operational impact, require independently verified improvement on **all incoming problems**: two points with paired lower bounds above zero, consistent family direction, and no more than one point lost on original traffic. Compare against uniform complete redraw, shuffling, unadapted models and cost-matched inference aggregation. Do not revive the failed lexical predictor or mistake inference switches for training effects.

## 4. My stronger bet

**Does correcting local credit suffice, or must we change which histories the student visits?**

The cheapest discriminating study compares logged training, conditional-uniform soft targets at every split along logged paths, and uniform complete-answer sampling with the same conditional soft targets along sampled paths. Match optimization budgets and evaluate fresh solver shifts. The latter two share a conditional target rule but differ in prefix visitation.

If correcting local decisions fails while changing visitation reliably repairs errors, that would challenge the proposed token-centric account and yield a more consequential paper. I would prioritize discovering that boundary over cataloguing progressively deeper splits.
