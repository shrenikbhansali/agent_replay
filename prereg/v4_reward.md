# Does a small block of inverted comparisons leave a trace in a public reward model?

27 December 2026. Follow-up to the [public conversion audit](v4_lineage.md), [DPO outcome study](v4_direct_public.md) and [four-answer test](v4_lists.md). We know those results, including poor agreement with fresh HelpSteer grades, length confounding and strong preference for the released winner on the training comparisons. This study enrolls eight additional public models. So far we have examined cards, file and tensor indexes, model and tokenizer metadata and the published paper. We have no scores from these eight models. All analyses using the existing DPO results as predictors are conditional on their observed results.

## A pre-existing comparison

The [paper](https://arxiv.org/pdf/2406.09279), Table 6, describes 259,851 training pairs for the mixed reward model. The [public data](https://huggingface.co/datasets/allenai/tulu-2.5-preference-data) contain 9,270 HelpSteer pairs, or 3.57%. Those [match](../results/v4/history/orientation.json) the single-source file as a multiset including orientation. In 7,168 uniquely aligned strict comparisons the exported winner has the lower four-attribute score. Its competitor has a higher rating on all four attributes on 1,478.

The roster is in [the immutable model manifest](v4_reward.json), SHA-256 `f162847846b072e2c87c855d6445b6f536785e834580e993b176fb03c9813cf0`. Two scales of a scalar reward model compare training on a mixture with training on UltraFeedback alone.

| Reward model size | Mixed | UltraFeedback | 13B PPO from mixed | 13B PPO from UltraFeedback |
| --- | --- | --- | --- | --- |
| 13B | [rm13](https://huggingface.co/allenai/tulu-v2.5-13b-preference-mix-rm) | [uf13](https://huggingface.co/allenai/tulu-v2.5-13b-uf-rm) | [ppo13](https://huggingface.co/allenai/tulu-v2.5-ppo-13b-uf-mean-13b-mix-rm) | [ppouf13](https://huggingface.co/allenai/tulu-v2.5-ppo-13b-uf-mean) |
| 70B | [rm70](https://huggingface.co/allenai/tulu-v2.5-70b-preference-mix-rm) | [uf70](https://huggingface.co/allenai/tulu-v2.5-70b-uf-rm) | [ppo70](https://huggingface.co/allenai/tulu-v2.5-ppo-13b-uf-mean-70b-mix-rm) | [ppouf70](https://huggingface.co/allenai/tulu-v2.5-ppo-13b-uf-mean-70b-uf-rm) |

Treat these as comparisons of released models with related training recipes. Data volume, source composition, training time, implementations and optimization histories can all differ. Even perfect recovery of a direction would not isolate the causal contribution of HelpSteer or imply a particular code defect. The PPO training prompts come from UltraFeedback. We do not assume that the PPO policies ever saw the HelpSteer training pairs during that stage.

## Fixed measurements

Reuse the entire [enrollment](../results/v4/public_orientation/enrollment.json), SHA-256 `52461d50bd00ce3c56bdce6d2787f36bc72897f3a78dea86ec6714d56006dc1d`. All models share the same 32,000-token SentencePiece model. Keep exactly those 68,233 answer sequences, beginning with BOS and ending with EOS, with the same question, answer and instruction template, and the same 2,048-token boundary. This comparison standardizes the actual scoring inputs. It does not require perfect reconstruction of the training tokenizer call.

* Scalar reward is the final token's score. This follows the [released trainer](https://github.com/hamishivi/EasyLM/blob/main/EasyLM/models/llama/llama_train_rm.py) and [pooling rule](https://github.com/hamishivi/EasyLM/blob/main/EasyLM/models/llama/llama_model.py). Save the penultimate score as a sensitivity, since the final answer token and EOS do not have interchangeable roles. Report the scale of scores, numerical ties and effects that survive requiring an absolute margin above 0.05 in native score units for both models.
* For each PPO policy use the total change in conditional log probability from the common Tülu 2 13B supervised reference. Treat it as a score diagnostic. It need not equal any reward learned by the corresponding scalar model. Also compare the raw likelihoods, mean change per completion token and total change before EOS. This is a comparison of likelihoods of fixed answers, not a generation-quality evaluation.
* Verify every shard against the manifest. Use local, non-executable configs, weights only, native bfloat16 parameters and FP16 evaluation as in [the precision check](v4_precision.md). Require lossless parameter conversion. Compare 24 predetermined answers spread across lengths to native, unpadded forwards, plus 24 pseudorandom remaining answers. For scalars require absolute error below 0.10 at both positions. For language models require error below 0.05 nats per body token and 0.30 on EOS. Report failed checks. If the first precision fails, rerun both members of that same comparison at a common higher precision or report it as missing. Any other change requires an explicit amendment.
* In each test give half credit to exact ties. Average comparisons within normalized prompt, then prompts equally. For an effect also give the raw count of improvements and regressions. Measure a change in win rates rather than subtracting scores on arbitrary scales. For paired differences form a prompt-level sample of mixed minus UltraFeedback win rates. Use a normal interval based on the sample standard error and report both 95% and Bonferroni intervals with coverage $1-0.05/6$ for each of six primary differences. These describe variation over prompts at the fixed models.

## Primary tests and decisions

Three positive directional predictions per reward scale. For each contrast, the numerator is the frequency of the listed choice under the mixture relative to the same frequency under the UltraFeedback model.

1. **Published winner.** Prefer the lower-rated exported winner in the 7,136 exposed strict pairs.
2. **Which minimum.** Prefer the actual exported winner to an unused answer on the same prompt with the same low rating (1,175 comparisons on 1,056 prompts).
3. **Which negative.** Prefer an unused answer to the actual rejected answer on the same prompt with the same rating as that rejected answer (2,751 comparisons on 2,360 prompts). In the stored `picked_neg` panel this means preferring the second response.

These three endpoints distinguish a simple inclination toward low scores from following both sides of the collector's choice. Require the six simultaneous lower bounds to exceed zero for a resolved joint shift. Report separately whether the mixture model actually prefers the indicated side more than 50% of the time. A model can exhibit the shift yet choose the higher grade most of the time.

## Limits and transfer

Report the entire fixed comparison suite. Include the 1,469 exposed cases with strict dominance, 953 score ties, exposed maximum versus chosen, a distinct component of the mixture (PRM800K), H4 strict, HelpSteer2-Preference, Arena and high-versus-low on validation. On validation separately give the two extremes, four-answer selection on the existing complete lists and the change with more candidates, retaining the shortest-response comparison. Distinguish transfer from exposed behavior. Report the within-10% length slice, longer and shorter first answers and the tie-ambiguous check. Track the same three primary comparisons on the four resulting PPO policies separately as secondary tests. Keep nulls and reversals. A positive result for an exposed reward model alone is insufficient for a claim of practical harm or persistence through PPO.

### Numeric clarification at 22:49 UTC before any of the eight runs

The lossless conversion requirement above is impossible for generic BF16 tensors containing small weights. Checking the already public-series 13B working scores revealed 3,402,167 rounded elements in the supervised predecessor with maximum absolute change $2^{-25}$. Use the same procedure as the existing precision test, report the rounded count, require zero overflow and a maximum difference at most $2^{-25}$ per parameter in the entire conversion. Check all 48 main anchors with the same FP16 parameters in single unpadded forwards. For the second 24 also check native BF16 before conversion as an additional sensitivity. Keep the original forward tolerances for admitting the primary analysis. Show the BF16 differences whether or not they meet those tolerances, and retain the interval check on small score margins. No outcome of a new comparison was inspected to choose these rules.
