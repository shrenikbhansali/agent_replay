# Direction review · when does a later token matter?

Assess the proposed generalization of the one-token training result to multiple correct continuations. The protected draft is represented by excerpts. The attached logs describe development data. On GenSelect, after the first split 244 of 753 ties still have competing successes. No new student has been trained on the later-split intervention. Please read the proposal and data critically and make a funding decision.

1. How large a conceptual advance is this over the protected paper? What is already implied by teacher forcing, prefix trees, or learning a position shortcut? Give the strongest case against the direction. Would you champion it for an ACL oral or Outstanding Paper today, upon a successful controlled result, or only with a specific further finding? No manuscript score or venue probabilities.
2. Identify the most damaging confound. Design **one decisive experiment** separating the role of a still-available competitor from ordinary token depth, surprisal, label exposure, local copying and format. Specify the exact intervention, what to match, a credible negative control, what outcome would falsify it and whether a model can observe which answers pass. Include a technically feasible way to test a late decision at the same target step and byte string.
3. What evidence would be sufficient for a significant claim about learning on real data? Give a minimum viable pilot, outcome on unseen tasks, support and uncertainty unit, a stop rule and an operational improvement or transfer test. Distinguish data accounting, inference effects and training effects. Recommend what to run next and what to avoid.
4. If you would make a different bet on a stronger paper, state it and the cheapest discriminating experiment. Give a concrete go / revise / stop decision for the proposal you saw.

Aim for 700–1,000 words. Respond independently. Neither reviewer has access to other reviews.
