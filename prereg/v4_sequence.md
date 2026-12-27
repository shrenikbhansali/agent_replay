# Identical preference records, different histories

27 December 2026. The [single-block experiments](v4_hidden_order.md) and [human tie experiment](v4_two_channels.md) motivate this follow-up. We have seen their first paired fits and all associated historical Zephyr analyses. We previously proposed [curriculum tests on program writers](v4_history.md). This version uses independently scored answers with no positions or source names in the wrapper. There have been no new continuations or scores from this design.

## A strong null

Imagine that two successive collectors credited opposite members of the same tie. Consider reprocessing both exports. Over the two stages each model sees each strict comparison twice, its winner unchanged. It sees every tied comparison exactly once in each direction. A log of the full multiset of labeled records cannot tell the two histories apart. Under the DPO loss their total objectives agree **as functions of every fixed policy**, including the reference. That equality also holds weighting the records by the scheduled step sizes, since the same question occupies the same step in every stage.

If $P,N$ denote the positive and negative assignments, set $E$ to the average of the two losses at every tie and the ordinary loss elsewhere. For step $i$ let $F_i^P,F_i^N,F_i^E$ use the fixed reference and the actual minibatch. For every fixed $\theta$ and weights $w_i$,

$$
\sum_i w_i (F_i^P+F_i^N)(\theta) = 2\sum_i w_i F_i^E(\theta).
$$

Updates occur at different policies. For smooth single-step plain gradient maps $U_A(x)=x-\eta g_A(x)$, the contrast
$U_P(U_N(x))-U_N(U_P(x))$ is
$\eta^2[(Dg_P)g_N-(Dg_N)g_P]+O(\eta^3)$.
The coefficient can have either sign and can be zero. This example illustrates why equality of static objectives need not imply equality after learning. It gives no quantitative prediction for AdamW, clipping or a full block of language model training.

## Intervention

Use Qwen3-8B and OLMo 3 7B. Use the already frozen 16,384 training comparisons and 512 updates per block on **each** of two independent training datasets. Keep every input token and microbatch fixed within a seed, including the ordering of answers within examples. Use the same base reference throughout. Start a new AdamW optimizer and identical per-step schedule at every block. Continue training the actual saved LoRA weights. At each transition require equality between the digest of the incoming trainable parameters and the previous final digest. Match paired initializations, strict labels, tied membership, physical records, their ordered batches and per-record total credit. Compare the histories below. This is a controlled test of the effect of training order, not a claim about how any released checkpoint was produced.

| Training data | P | N | E | Paired seeds |
| --- | --- | --- | --- | --- |
| UltraFeedback H4 | Released label | Reverse the ties | Equal loss on the two labels | 143101–143103 |
| Arena | Preassigned positive human tie rule | Its opposite | Equal loss on the two labels | 145801–145803 |

* **Balanced history.** Compare NP to PN, oriented toward the assignment learned more recently in NP. Reuse the actual N and P adapters as the starting points. These are the same labeled records in a different order.
* **Common final training.** Compare NPE to PNE after a third, identical block of equal loss with a fresh optimizer. The final 512 updates now receive identical training inputs and labels. Report the fraction of the prior change remaining only when the initial effect is resolved, and show both raw estimates even when this fraction is undefined.
* **Matched continuation controls as capacity permits.** PE against NE measures the effect of equal-loss replay after only one assignment, without the opposite block. PP against NN measures continued exposure. Keep both distinct from NP versus PN. Report P versus N on the same outcomes and starting seeds. Fit the first pair of seeds on both datasets and readers before converting a pilot into a replication claim. Use all three seeds for conclusions about persistence and recency.

## Outcomes

Keep the same implicit-reward scores and zero margins worth half a win. On H4 training use the higher empirical exposure in [the external design](v4_hidden_external.md) and the same two primary populations, Arena and AlpacaEval. On Arena training use the [locked graph prediction](v4_two_channels.md) with direct comparisons among the eight generators excluded from training. The primary populations are H4 strict and AlpacaEval. Give the actual strict or human vote accuracy wherever available, and report raw likelihood and reference-adjusted mean-token controls separately.

Report the paired percentage-point change favoring the predicted side. A positive NP minus PN is evidence for recency in the assigned direction. A positive NPE minus PNE is survival of that direction after equal-loss replay. A negative value indicates the opposite direction. Use 10,000 paired resamples of prompt clusters and paired seeds, pooling comparison counts within the chosen prompt clusters, and a prompt-only interval per panel. Use fixed seed 146923 and report each fit separately. Give 95% descriptive intervals. For joint claims about recency use the eight directional tests (two training collections, two readers and two target populations) with two-sided Bonferroni coverage of 99.375%. Treat common-final survival as a separate eight-test family with the same rule. Require positive lower simultaneous bounds and all three seed signs for a positive joint claim. Otherwise identify which tests remain uncertain. All predictions on the original evaluation populations are prospective for these histories only. Repeated prompts and fits are shared with prior studies.

## Interpretation

An order effect on the reward ranking would show that an aggregate audit can miss what the policy learned even with the complete labeled multiset in hand. A decline in magnitude or a null after E would support the corrective value of subsequent neutral supervision on this dimension. Neither alone implies better truthfulness, utility, safety, learning of an explicit author identity or endogenous self-improvement.
