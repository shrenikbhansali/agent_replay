# Can we forecast the effect of flipping ties from the words in the dataset?

27 December 2026. We have seen the UltraFeedback results in [the hidden source study](v4_hidden_source.md) and the enrollment and source mix of [both transfer populations](v4_hidden_external.md). E1.5 model scores for these transfer populations are still uncomputed. We have no lexical predictions yet. This is a secondary test of an explanation, separate from the primary source-exposure tests. We will freeze the predictions before any external model comparison.

## One simple predictor

For one passing pair let $\ell_\theta(y)$ be the response log probability given the prompt. For a true pairwise DPO loss with common reference and inverse temperature $\beta$, the loss for chosen $a$ minus the loss for chosen $b$ is exactly $-\beta[(\ell_\theta(a)-\ell_\theta(b))-(\ell_{ref}(a)-\ell_{ref}(b))]$. At the same parameter value, the gradient difference is therefore independent of the margin. A local gradient step compares inner products between training and test gradient differences. Neither equality identifies a trained neural network with a lexical rule.

As a deliberately cheap proxy, use normalized TF–IDF vectors of **response** subword counts alone. Reuse the original tokenizer, chat boundary, clipping and EOS. For a response $y$ and token $j$ with positive count $c_j$, the unnormalized weight is $(1+\ln c_j)(1+\ln((1+N)/(1+df_j)))$. Zero counts contribute zero. Divide each vector by its Euclidean norm. Treat both sides of each training tie as documents. Use all distinct-at-strip training ties before the batch trim, including the one whitespace variant. Ignore the strict comparisons entirely. Set

$$
w = \mathrm{mean}_{ties}[\phi(y_{released})-\phi(y_{other})],
\quad s(a,b)=w^\top (\phi(a)-\phi(b)).
$$

Prediction for Released minus Reversed is a shift toward $a$ if $s>0$, toward $b$ if $s<0$, abstaining if equal. The predictor uses no source labels, quality labels at test, fitted language model, change in hyperparameters across banks or discrimination threshold. It requires both anonymous answers at prediction time. This is a forecast of **sensitivity to a training intervention**, not correctness, experiment-free assessment of a black-box model, or a claim about internal source recognition.

## Endpoints and checks

- In H4 strict and tied pairs, evaluate on all held-out answers separately. For each contrast $D$ use the paired difference in the two arms' implicit reward wins for side $a$, in points. Primary scalar $T=\mathrm{mean}[\mathrm{sign}(s)D]$ includes abstentions at zero. With no numeric ties, the point value divided by the rate of changes is directional excess accuracy among changes. Report conditional concordance on nonzero changes, counting abstentions as half. Report all three paired seeds. Primary external requirement is a positive lower bound on $T$ in **both** Arena and AlpacaEval at 97.5% bootstrap intervals, with every paired fit positive. Use the prompt-cluster and fit resampling scheme in [the external plan](v4_hidden_external.md). If the external source-exposure test and lexical test disagree, report both.
- Compare in paired draws with (a) favoring the response direction implied by the mean difference in log token count among training ties, (b) the fixed source exposure predictor, and (c) on H4, actual source order. Source contrasts use only unique exact origin assignments. Give an abstention count. Report the correlation between signed scores and change in DPO logit margin after including both pair orders symmetrically. All secondary intervals are descriptive.
- On uniquely aligned sources, orient by sorted source pair, group by exact source pair and a 3-bin response length ratio (below 0.8, 0.8 to 1.25 inclusive, above 1.25). Center responses and lexical contrasts within those groups. Report residual signed-score correlation with the shift in logit margin, excluding singleton groups. Also show it on H4 without training overlaps, detected name mentions or clipping. This asks whether the prediction contains information within the same pairing of generator identities. It does not eliminate unmeasured style or quality differences.
- Archive digests, counts and aggregate estimates. Individual token weights, responses and model likelihoods stay local. Keep the original public test failure for E1.5 visible throughout.
