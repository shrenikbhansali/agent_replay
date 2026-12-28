# A model ranking test with no repeated comparisons

28 December 2026 UTC. [Assignment salts](v4_pairing_salts.json) · [Parent enrollment](v4_fallback.md) · [Motivating version comparison](../results/v4/history/split_current.json) · [Historical controls](v4_incidence.md).

We found that deleting repeated answer pairs from a real split comparison left many shared winners. This experiment tests a stronger possibility. **Can two tests reverse a model ranking while using the very same questions and answers once each, identical rank-gap counts, and zero repeat comparisons?** We define the tests before either model is fitted. The construction requires information about training exposure. It is a prospective stress test of an evaluation criterion. Natural frequency is a separate question.

## One question

Assume four answers ranked strictly $A>B>C>D$ by the benchmark. Train on **B over C only**, or omit this question entirely. For every question form two possible tests of two correct comparisons each.

| Matching | Comparisons | Previously chosen B | Previously rejected C |
|---|---|---|---|
| $+$ | $A>C$, $B>D$ | wins | loses |
| $-$ | $A>B$, $C>D$ | loses | wins |

No test includes B against C or its reverse. Both use every answer exactly once. A wins and D loses under both. One question's plus pairs have rank gaps of two, whereas the minus pairs have rank gaps of one. We therefore balance the two matchings across questions **exactly** in each test.

## A constraint and a prediction

Let $s$ be any scalar response score on a fixed question. Define $V_+$ as the average score difference in the two correct orientations in the first row and $V_-$ similarly in the second. Direct cancellation gives

$$
 V_+-V_-=s_B-s_C,\qquad V_++V_-=s_A-s_D.
$$

Thus the margin of a deleted training pair is exactly recoverable from two test means. The difference is independent of the model's scores on the two outer alternatives. For **accuracy**, let $W(x,y)=1[x>y]+0.5\,1[x=y]$. Replacing differences by wins in the two test means gives

$$
 V_+-V_-=\tfrac12 \sum_{a\in\{s_A,s_D\}}[W(s_B,a)-W(s_C,a)].
$$

Each outside answer contributes in the direction of $s_B-s_C$ if its score lies between the two middle scores, with half weight at a single tied endpoint. Otherwise it contributes nothing. Training could increase the margin without changing the accuracy of a single held-out comparison. The constraint alone **does not imply** a change in ranking.

## Split, learners and benchmarks

1. Use the common complete-context [four-response banks](../src/v4/fallback_data.py) of machine-rated UltraFeedback and human-rated HelpSteer. Require the original strict ranking, two compatible tokenizers and no truncation. Keep the first multiple of 64 training questions from the fixed ordering (target 1,536). Keep all held-out questions for the control. The same questions may occur in earlier work. The new fits have no other preference updates. There are no results of the parent randomized intervention yet.
2. Use **one common split per dataset for all models and seeds**. Pair questions by lexicographically sorting the three adjacent score gaps, the full grade tuple, then a salted hash of the enrolled index. Use independent fair hash bits to assign one member of each pair to X and the other to Y. Keep a flag for exact equality of the grade-gap tuple. No rerandomization. Each reader learns B over C only on its half. The two policies see disjoint adaptation prompts and receive equal numbers of strictly correct labels. Share optimizer slots by paired question, order of pairs, initialization, and steps within seed. Only the selected B and C enter updates. Do not pass grades, ranks or source IDs to the network. Publish fingerprints before GPU updates.
3. Use Qwen3-8B and OLMo 3 7B instruction models, keeping the [DPO and LoRA recipe](../src/v4/uf_network.py), 32 prompts per update, two epochs, shuffled afresh across pairs, rate schedule across both. Use seeds 149301, 149302, 149303. Score after one epoch as a secondary measure and after two for the main analysis. Reuse the checked unadapted references from the parent trial. Score all four responses independently in all cases. Do not fit any predictor. Use summed conditional log probability gain over the initialization, including EOS. Give sensitivity to per-token gain, absolute log probability, and per-token absolute log probability.
4. Put $z_i=+1$ for an X training question and $-1$ for a Y training question. Define test 1 to use $V_{z_i}$ and test 2 to use $V_{-z_i}$. Both are fully specified by the split without any access to learned scores. Each test uses exactly one plus and one minus within each matched pair of questions. They agree on the total counts of every **ordered rank comparison**, on which questions and answers occur, and on the number of prompts and responses seen by each policy. Every test edge shares exactly one answer with the training comparison of the exposed learner, without duplicating it. The other learner was never adapted on the prompt. These statements refer to the controlled preference updates only.
5. Validate the complete assignment table, readout order, all counts, instruction and score guards, common initializations, exact test/training exclusion and equal rank-pair counts. Check both algebraic identities and the independent score-crossing calculation down to numerical tolerance. Include the subset of blocks with identical adjacent score gaps on both prompts. That subset exactly balances the **numerical grade gap** distributions in addition to the rank gaps. Rank distance alone is a weak proxy for difficulty. The panels need not be equally hard for any given model.

## Analysis

For each reader and dataset report accuracy on each test and $D_1,D_2$, the two X-minus-Y accuracy differences. Primary is $D_1-D_2$. Predict a positive difference. A **ranking reversal** requires the stronger $D_1>0>D_2$. Equivalently the change must beat the common displacement, $D_1-D_2>|D_1+D_2|$. Report both halves, each individual seed, the paired score-margin identity, the accuracy on the original B versus C comparison, the completely new A versus D comparison, and how often outer scores sit outside the B to C interval. Confirm that the margin difference equals the between-model shift on B versus C oriented by exposure. The score of the deleted comparison itself never enters the definition of the observed tests.

* Use all three seeds for the main estimates, showing the first paired seed as a pilot. Resample paired question blocks, then resample seeds as a second shared axis, 10,000 times, carrying all outcomes together. Give descriptive 95% intervals and 98.75% intervals for all four primary effects, with 99.375% intervals for the eight individual gaps. Require a positive primary lower simultaneous bound in all four populations for a general interaction. Require a positive lower bound for $D_1$ and a negative upper bound for $D_2$ at that stronger coverage in every population for a general resolved reversal. Show the number of individual reversals across fits.
* Also test the sharp null of invariance to the randomized assignments, with 10,000 independent flips of the assignment within matched blocks, applying the same flip across seeds and readers. Average the seed differences inside each block before multiplying by flips. Use a two-sided statistic with plus-one correction. This is a sharp-null test integrated over a fixed assignment design. Trained policies depend on all questions, and resampling is descriptive rather than uncertainty over arbitrary possible training populations.
* Keep controls under a separate independent hash orientation on the training blocks, then an independent orientation on similarly paired held-out prompts never used in either adaptation. Discard one held-out question by fixed sort if the count is odd, for balance. Report both positive and null outcomes. No extrapolation to unknown training exposure or to the natural frequency of these conditions. Scores within a question share the same observations and are never independent votes.
* A persistent reversal on real benchmarks would justify requiring prompt-level separation even when a comparison evaluator matches every test response and balances rank difficulty. A margin result alone is an algebraic diagnostic. A null accuracy interaction would show a limit to the operational argument. In either case, keep the original public version result separate from this designed construction.
