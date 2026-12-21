# A 250-slot experience buffer can hold 175 distinct examples

20 December 2026 • [Design before simulation](678_pre.md) · [Released TRACE training counts](../results/program/499/inventory.json) · [Independent implementation](../src/admission678.py) · [Expected exposures](../results/program/678/theory.csv) · [Seed histories](../results/program/678/histories.csv) · [Summaries](../results/program/678/summary.csv) · [Receipt 7851491](../results/program/678/checked.json)

## Two meanings of uniform replay

Algorithm 1 of [On Tiny Episodic Memories](https://arxiv.org/pdf/1902.10486) trains on an incoming batch plus rehearsal and offers just the incoming batch for storage. The [CaLLM preprint](https://arxiv.org/pdf/2610.36994) uses TRACE-8 and a synthetically augmented 19-task dialogue suite derived from CITB. Its [released experience replay comparator](https://github.com/Bilgecelik/CaLLM-code/blob/a5275c001c82b53056b2b408f34cfa951f20dc08/baselines/er.py#L137-L156) draws from memory after the first dataset, concatenates the examples with the current batch, computes the loss, then offers the concatenated inputs back to memory. The [reservoir](https://github.com/Bilgecelik/CaLLM-code/blob/a5275c001c82b53056b2b408f34cfa951f20dc08/baselines/er.py#L58-L82) counts every offer. Sampling without replacement across slots allows different copies of the same record. The two implementations agree that storage is uniform over offers. They disagree on what an offer is.

We model the [eight-task order](https://github.com/Bilgecelik/CaLLM-code/blob/a5275c001c82b53056b2b408f34cfa951f20dc08/main.py#L39-L44), [250-slot baseline](https://github.com/Bilgecelik/CaLLM-code/blob/a5275c001c82b53056b2b408f34cfa951f20dc08/main.py#L363-L380) and [batch and epoch choices](https://github.com/Bilgecelik/CaLLM-code/blob/a5275c001c82b53056b2b408f34cfa951f20dc08/scripts/run_baseline_er_ewc_grid_search.sh#L18-L30) as one uninterrupted stream. There are 5,000 fresh training rows per task per epoch. Each of 64 simulated streams uses random permutations and uniform sampling of memory slots in batches of 16 with a last batch of eight. Batch positions and slot draws are matched before the two insertions. We also remap task identities in reverse under the very same draws. This is a training-only model of the sampling law. It omits training dynamics, early termination, distributed sharding, random sequence lengths and any calls for validation. We did not run the external trainer. These calculations describe neither the scores nor the actual logs of the authors.

## Why the first task stays overrepresented

Let $p$ be the vector of fractions in a full reservoir after $n$ offers. The next $b$ incoming examples all come from task $i$, with unit vector $e_i$. Let $a=1$ if the $b$ replayed examples are re-offered and $a=0$ otherwise. Draw replay uniformly before any insertion. An existing slot survives all $b(1+a)$ new offers with probability $n/(n+b(1+a))$. Each new offer has the same marginal inclusion probability, capacity divided by the new offer count. Conditional on the bank, the expected sum of source indicators over replayed records is $bp$. Consequently

$$
\mathbb E[p'\mid p] = \frac{(n+ab)p+b e_i}{n+(1+a)b}
                    = p+\frac{b}{n+(1+a)b}(e_i-p).
$$

The expression is linear in $p$ and $n$ is deterministic here. Walk the recursion once to obtain every task's expected final share and cumulative exposure without approximation. As batch size becomes small relative to each equal task length, the first task's expected share after $T$ tasks approaches $1/T$ with incoming-only admission, and $1/\sqrt{2T-1}$ with reinsertion. In the latter case $n$ increases by $2b$ each step and survival of the first task's expected mass multiplies by $1-b/(n+2b)$, giving one half the log ratio of final to initial offer counts in the negative log survival limit. For $T=8$ the finite three-epoch expectation is **25.83% in position one and 6.90% in position eight**, against 12.5% each. The two-slot check in the receipt separately enumerates every replay and admission outcome for one step.

| Epochs per task | Offered for storage | Offers | Replay positions | Mean distinct row IDs | Distinct normalized prompts | Effective records | First / last slots |
|---|---|---:|---:|---:|---:|---:|---:|
| 3 | Incoming | 120,000 | 105,000 | 249.38 | 246.91 | 248.77 | 31.03 / 30.56 |
| 3 | Mixed | 225,000 | 105,000 | 174.63 | 173.86 | 130.32 | 64.83 / 17.20 |
| 5 | Incoming | 200,000 | 175,000 | 249.42 | 246.86 | 248.86 | 31.23 / 30.69 |
| 5 | Mixed | 375,000 | 175,000 | 176.56 | 175.83 | 132.93 | 63.14 / 16.63 |

Figures are means over histories, including unrounded counts in the linked CSV. Effective records are $1/\sum_j p_j^2$ for empirical **row** frequencies among slots. Normalized prompts refer to the original row. The loader may also [crop a retrieved record to the current width](https://github.com/Bilgecelik/CaLLM-code/blob/a5275c001c82b53056b2b408f34cfa951f20dc08/baselines/er.py#L74-L113). Reversing the stream changes which dataset receives extra slots. It gives 173.33 distinct normalized prompts under the mixed three-epoch rule. Only 9.55% of expected replay positions there are from the current task, compared with 13.83% with incoming-only admission. This last quantity depends on the within-task draw schedule. An equal number of retrievals need not mean equal exposure to **previous tasks**.

## Implication

For the agent study use an identifier of the source attempt, an identifier of the current rendering and an exposure log. Insert each independently acquired record once in the primary uniform baseline. Preserve multiplicity in the alternative comparator. Record examples struck from storage when the harness rewrites an episode, generates alternate descriptions or decomposes it into individual actions. Equalize or disclose independent examples, historical positions, prompt and target tokens and effective source coverage. Treat an improvement over reinsertion alone as insufficient evidence of better replay.

Keep the scoring path read-only. The inspected [loss function](https://github.com/Bilgecelik/CaLLM-code/blob/a5275c001c82b53056b2b408f34cfa951f20dc08/baselines/er.py#L137-L156) itself does not guard writes by training mode. Whether a particular trainer version and run calls that function on an evaluation batch is a separate execution question. We draw no conclusion here about validation contamination. In our tests the training readers admit only named training records. The [static checks](../results/program/679/checked.json) validate the concatenation and call sites without invoking upstream tools.

