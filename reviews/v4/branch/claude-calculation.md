# Editorial decision: which revision to submit

## Decision

Submit the program paper, reframed and pruned. Add the constructed arithmetic study as a scope test, and report its failed preregistered criteria openly. Keep the one-seed academic pilot out of the evidence base.

The newer evidence does point toward a different and better thesis. Some of what it shows is favorable and some is unfavorable. But the version that would justify an oral, a general mechanism that applies to natural data, depends on experiments that are still running.

## What the paper should be remembered for

A reader brings a common problem. Fine-tuning data often contains several correct targets, and some arbitrary convention picks one: first passing answer, last passing answer, or teacher order. The obvious view is that this is harmless, because every target is correct and every token gets equal total credit.

The manuscript shows the view is incomplete. Take two passing programs that share `return` and then split (`min(a,b)` vs `a if a<b else b`). Under teacher forcing, only one position presents both answers as alternatives after the same prefix. Every later token follows a prefix that already identifies its program.

Changing which display order gets credit at that single position (0.31–1.84% of supervised tokens) moves the order effect by 35–75 points (Fig. 2, Table 10). Concretely, this is the gap in accuracy between showing the passing proposal first and showing it last. Three results make the effect hard to dismiss:

- **It beats its own continuation.** Even when every later token favors the opposite slot (OPPOSED), the effect barely moves (Table 9: shifting credit at j moves the gap 73.5–150.9 pp; shifting credit on all later tokens moves it at most 15.8 pp).
- **It produces paired, opposite errors on new problems.** Two writers that both solve a problem alone fail in opposite, predictable orders 1,034 times, with 0 mirror cases.
- **Counts cannot see it.** In the heading experiment (Section 6), token and reply marginals are identical across histories, yet changing only the first line flips all four grades in 2,106 cases, again with 0 reversals.

I recomputed these from the tables, and they reconcile:

| Claim | Check |
|---|---|
| 1,034 paired errors | 403+392+239 (Table 12) |
| 5,742 opportunities | 957×6 |
| 456 distinct problems | 188+168+100 |
| 6,905/7,002 grade swaps (98.6%) | Table 3 |
| 357 swaps one step later | Table 34 |
| 2,106 heading flips | 408+680+373+537+77+31 |
| 1,854 exact-copy cases | Table 31 |
| 2,196 vs 2,202 symmetric-control swaps | Table 38 |

The transferable lesson is this. **When supervision has ties, what a model learns about which source to trust is set where the tied targets branch, not by how often each target is credited.** An audit that counts targets misses it.

## What the newer evidence changes

### 1. "Beyond copying" is real but confined to an externalized route

In the constructed invoice task, the wrong total never appears in the input. The writer has to evaluate one card's quote and then add the other card's price.

- **Qwen.** FIRST shifts final accuracy by C = 68.9 pp [58.7, 81.3]. On 33.9% of held-out families, the writer passes every binding competence check and still derives the specific wrong total in the predicted order. That is a computed error, not a copied string.
- **OLMo.** C = 12.1 pp [9.2, 15.1], which misses the registered lower bound of 10 (recorded as `effect: False`). OLMo also shows 0 aligned paired switches. I cannot reconcile a 12-point contrast with zero switches without the event definition.
- **Both families, direct answer.** When the writer is asked for the total without an intermediate, the effect is about zero (Qwen 0.13, OLMo 0.09 pp).
- **Both families, forced prefix.** OLMo's residual history effect at a fixed valid intermediate lies within ±5 points [−1.6, 2.1]. Qwen's does not [1.6, 7.6] (`fixed_valid: False`).

So the broad interpretation fails its own joint criteria in both families. What survives is narrower and still interesting. The arbitrary convention teaches **which computation route to write down**, and the model then executes that route faithfully. Nothing shows the model's answer changes when it does not verbalize a route. That boundary belongs in the abstract.

### 2. The "one token later" specificity does not travel

In the program study, NEXT is about zero. In arithmetic, Qwen's NEXT is 25.4 pp [22.7, 28.1]. In the GSM pilot, Qwen's NEXT is −8.3 [−13.8, −2.8].

**Inference, not verified:** Qwen splits digits, so its NEXT token likely stays inside the number. OLMo's NEXT is likely a delimiter. The abstract's line "moving the intervention one token later reduces that count to two" therefore depends on tokenization and output format, and must be qualified.

### 3. The gradient diagnostic leaves a strong rival alive

At initialization, FIRST's share of the net signed gradient is 0.29 (OLMo Python), 0.58 (Qwen Python), 0.79 (OLMo SQL) and 0.88 (Qwen SQL). At the end of symmetric training it is 0.94–0.997 in all four panels.

This rise is largely forced by the setup and should not be presented as support. Under symmetric training:

- the branch target stays irreducibly 50/50, so its logit-difference gradient never decays (Eq. 2);
- every later target becomes deterministic, so its signed contrast decays.

### 4. The natural-frequency test is currently null

In GenSelect, Logged minus Draw is +0.52 (OLMo) and +0.57 (Qwen) on the full difference of gaps. The 95% intervals are about ±5 and the seed signs are mixed. The positive control (Early/Late) is unfinished, so the null cannot yet be interpreted: the pipeline may simply be insensitive.

### 5. The practical method is not supported

The writers add little or nothing over the stronger proposer:

- Table 5: "Solo," the stronger proposer alone, matches or beats every writer except Qwen on BIRD. A fixed solver priority with a visible check beats them all (BIRD 44.4 vs ≤42.9; APPS 59.8 vs ≤51.9).
- Section 4: Qwen scores 69.7% with suggestions vs 72.6% alone; returning Mistral's proposal scores 73.6%.

Shared is a diagnostic, not a remedy.

## The alternative explanation that survives

**Persistent-ambiguity gradient.** Nothing is special about a decision being first or structural. Credit placed at any position whose loss cannot be driven to zero keeps accumulating gradient. Credit at positions that become predictable fades. The tie branch happens to be the only such position in a two-answer design.

This account predicts every program result in the manuscript, including LATER ≈ 0 despite LATER carrying the larger initial gradient on OLMo Python. It is also more general than the paper's framing: it would cover multi-reference translation, preference data and math derivations.

The manuscript's own Appendix E partly favors "ambiguity" over "firstness." When tag and program are both ambiguous decisions, the later program decision controls accuracy (independent −30.8 to −62.2 pp vs linked +34.1 to +77.2 pp), while tag preference stays at 85–100 pp.

A second rival: the writer learns a **slot or route pointer**, not anything about evidence use. The direct-answer null favors the pointer account.

If both accounts had equal evidence, the gradient account would leave the field more to build on, because it predicts which positions matter in any multi-target SFT setting. The paper should frame its claim so that either outcome is a result.

## Predicting vs controlling

**Prediction is the scientific contribution.** From the prefix structure of the training ties alone, you can predict the sign of the error direction on unseen conflicts, including when every marginal count is matched (heading study) and when every later token argues the other way.

**Control is generic.** Token exchange at inference redirects copies equally well in symmetric writers (2,196 vs 2,202 swaps on the 2,221 common events). It shows that the error is a one-token routing event at test time. It is not evidence for the training mechanism. Present it that way.

## What is supported today vs what is contingent

**Supported today** (three seeds, six panels, new proposers on HumanEval+/MBPP+): first-difference credit predicts and reverses which wrong source a writer follows on new code and SQL problems. The heading study shows target counts cannot reveal this. In a constructed arithmetic task, one family (Qwen) also derives novel wrong totals through the selected route, but only when it writes the route. The scope is greedy decoding, short outputs and two 7–8B families.

**Contingent on pending work:**

- the mechanism (structural priority vs persistent gradient);
- natural prevalence (GenSelect positive control);
- academic generalization (three-seed GSM8K/SVAMP/Tab). On the pilot so far, the sampling lower bound is negative in 11 of 12 cells, and the competence-qualified aligned cases are only 1–11%.

## Lead, cut, and first slide

**Lead with** the heading study as Figure 1: identical counts, opposite mistakes. Follow it with the OPPOSED 2×2 table and the arithmetic direct-answer boundary.

**Keep:**

- the program evidence; it is the only complete, multi-seed, transfer-tested core;
- Table 1 and Table 12 with their denominators: 1,034 of 2,630 joint solo successes (39.3%), and 1,034 of 5,742 overall.

**Cut or demote:**

- the Shared/Draw utility framing (one sentence plus the Check baseline);
- the single-seed larger writers (appendix; the Mistral APPS panel has 0 unaided successes);
- the academic pilot until three seeds exist;
- any sampling claim beyond the invoice bounds.

**First slide:** "When correct training targets tie, fine-tuning learns which source to follow at the token where they branch. On new problems, that predicts which wrong source the model follows. In arithmetic, the model then computes a new wrong answer from that source, but only when it writes the route out."

## Two experiments that could change an oral recommendation

### 1. Discriminate structural priority from persistent gradient

The running experiment matches initial gradient norms at a later position k. It cannot discriminate between the two accounts, because k's loss decays during training while j's does not. Both accounts predict C_J ≫ C_K under that design.

**Most discriminating control:** sustain k's signed-gradient norm at j's level throughout training by rescaling its weight each step. An alternative is to design a three-answer tie that creates a genuinely ambiguous branch after j.

**Falsification boundary:**

- If sustained-k gives C_K ≥ C_J/2 with positive adjusted lower bounds in at least one SQL panel and APPS for both writers, the structural claim falls. The paper becomes "ambiguity-weighted credit," which is broader and arguably better.
- If C_K stays within ±5 pp while the manipulation check passes, the gradient account is seriously weakened (Adam normalization caveat remains).

**Cost:** roughly one extra backward pass per step on about 1,000 ties. Worth it: whichever way it comes out, the result gives the paper a mechanism.

### 2. Finish the natural-frequency test with its positive control

**Control:** Early minus Late on the same GenSelect sample, same fit, same seeds.

**Falsification boundary:**

- Positive control lower bound > 0 in both families, with Logged − Draw within ±2 pp: the mechanism exists but this natural convention is too diluted to matter. That is a useful, publishable boundary, and it removes the "audit your pipeline" call to action.
- Logged − Draw positive in both families with all seeds positive: the practical claim becomes real.
- Positive control fails: the natural-data apparatus is uninformative, and no prevalence claim of either kind can be made.

**Cost:** low; the runs are already in progress. This is essential before any statement about real pipelines.

Completing the academic seeds is necessary to include that study at all. On its current trajectory, however, it would narrow the claim rather than make the case for an oral.

## Limits of this review

- I could not access per-item records, code, or the event definitions behind OLMo's zero aligned switches alongside its 12-point contrast.
- The naming is ambiguous: "o37" denotes the OLMo writer in the arithmetic results but the source pair in the pilot.
- I could not tell what the arithmetic NEXT token was per tokenizer.
- I could not determine the sign convention of `first_wrong_total`. Its negative value is consistent with the registered "opposite-sign" prediction.
- I could not check contamination or verify the GenSelect enrollment.
- All bootstrap intervals rest on three seeds (one in the pilot) and say little about variability across optimization runs.
