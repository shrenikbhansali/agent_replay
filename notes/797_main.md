# Numbering a changing action menu

21 December 2026, 00:29 UTC · [Design](794_pre.md) · [7B effects](../results/program/797/olmo7/main/effects.csv) · [1B effects](../results/program/797/olmo1/main/effects.csv) · [Initial decisions](../results/program/797/olmo7/main/switches.csv)

We gave both learners exactly the same numbered menus. D learned to write the full action, I its integer. Among accepted typed choices on 224 earlier layouts, the numeric share was 100% for I and 0% for D under both rehearsals and displays at both sizes. Mean 7B success was 92.0–94.2% across those eight systems. The four I means in neutral-neutral, neutral-ranked, ranked-neutral, ranked-ranked order are 92.4%, 94.2%, 92.9% and 92.4%. Rehearsal precedes display in this naming convention.

The primary 7B contrast between the effects of display alignment for I and D is **−2.23 points [−5.80, 1.79]** on earlier games. The 1B result is +1.79 [−2.23, 6.25]. Across 896 layouts the estimates are +0.56 [−1.00, 2.23] and −0.22 [−2.23, 1.67]. Paired intervals resample seed indices shared across levels. There is little support for the predicted larger effect on completed games when choosing a number. Upper bounds only apply to this fixed menu algorithm, training procedure and development set.

On the 93 earlier layouts where the recommendation changed position, 7B agents that answer with numbers changed the initial action on one layout for either rehearsal. Command learners changed on zero or one. At 1B the equivalent numbers are 6 and 18 for integer learners and 3 and 1 for command learners. The smaller model sometimes changes its initial decision without a clear gain in completed games. The separate number permutation and practice controls in 794 remain to be run.
