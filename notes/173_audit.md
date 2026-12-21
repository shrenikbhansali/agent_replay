# Test inputs frozen before learning

CPU 7779515 found 220 eligible cities, 3,796 restaurant and 2,120 accommodation records after filtering. Across each of three splits, all 168 cities are assigned once without reuse of any normalized listing across the four stages. The menus have different prices and ratings. Both current and calibration decisions were checked against a second implementation of the selection rule. In every pair of earlier histories 6,144 of 12,288 answers differ. On all arms except retained replay, all continuation inputs and answers are identical across both histories. Half the assigned availability flags change in the contrast Restricted versus Alternating. In each split 4,096 held-out generation and choice prompts were audited for both histories.

CPU 7779524 verified both OLMo tokenizers, 51,386 distinct inputs and all 102,772 input-completion boundaries across the three splits. Longest prompt 103 tokens, longest answer 24 tokens excluding EOS. Both complete the same 5,300 names with identical encodings. All are single-turn, offline simulated recommendations.

[Hashes](../results/cl/travel_feed/hashes.csv) 0cd493830e2753513d04d82eb4a0fa366775486a90be76bfc093f66f8301a02f. [Filtered inventory](../results/cl/travel_feed/public.json) 075bcf6f8edc866e2b756d0e1ca127c9e99ebccaf5dca720e234292c912c7500. See [data attribution](172_travel_screen.md).
