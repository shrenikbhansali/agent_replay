# The procedural controls win at both decision points

20 December. [Protocol](525_pre.md) · [train-only population](521_results.md) · [native simulator checks](508_results.md) · [decision code](../src/shop525.py) · [reader](../src/read525.py) · [independent verification](../src/verify525.py) · [joint analysis](../src/audit525.py). These are development screens with 384 training requests, one per target product in 148 query groups. The search terms are fixed. The buyer sees only the first ten search results and can inspect one listing, apart from the explicit three-preview control. The agent uses visible options and makes one simulated checkout. All 4,224 trials submitted within 15 commands. Every trace was replayed before scoring. Each score is earned by the actual commands and independently recomputed by the isolated server.

A selects the first listing. L matches goal words and phrases and, for listings, also considers price and rank. M asks the reader to select one of the presented choices. X inspects three leading lexical results, backs out and selects again using evidence from the available options. The two letters name the listing rule and then the option rule. Costs sum across all 384 games. Tokens count model prompt inputs, excluding padding. A scored label choice is one model call.

| Buyer | Mode | Full successes | Mean reward | Actions | Model calls | Input tokens |
|---|---|---:|---:|---:|---:|---:|
| [First listing](../results/program/525/fixed/scripts/summary.csv) | AL | 120 | .5904 | 1,555 | 0 | 0 |
| [Lexical](../results/program/525/fixed/scripts/summary.csv) | LL | 153 | .6851 | 1,570 | 0 | 0 |
| [Three previews](../results/program/525/fixed/scripts/summary.csv) | XL | 162 | .7029 | 3,857 | 0 | 0 |
| [OLMo 7B](../results/program/525/olmo7/model/summary.csv) | ML | 87 | .5461 | 1,538 | 384 | 225,161 |
| [OLMo 7B](../results/program/525/olmo7/model/summary.csv) | MM | 66 | .5156 | 1,538 | 770 | 308,500 |
| [OLMo 7B](../results/program/525/olmo7/options/summary.csv) | LM | 125 | .6502 | 1,570 | 418 | 92,510 |
| [OLMo 7B](../results/program/525/olmo7/options/summary.csv) | AM | 101 | .5628 | 1,555 | 403 | 89,067 |
| [Zephyr 7B](../results/program/525/zd/model/summary.csv) | ML | 110 | .6182 | 1,558 | 384 | 279,933 |
| [Zephyr 7B](../results/program/525/zd/model/summary.csv) | MM | 85 | .5880 | 1,558 | 790 | 382,926 |
| [Zephyr 7B](../results/program/525/zd/options/summary.csv) | LM | 129 | .6575 | 1,570 | 418 | 109,027 |
| [Zephyr 7B](../results/program/525/zd/options/summary.csv) | AM | 100 | .5671 | 1,555 | 403 | 104,636 |

**Results.** [All paired differences](../results/program/525/paired/contrasts.csv) use 10,000 resamples of normalized query groups, retaining all requests in each sampled group. The primary interaction on reward, MM − LM − ML + LL, was +.0045 [−.0076, .0162] for OLMo and −.0026 [−.0134, .0078] for Zephyr. Neither supports a clear interaction. The direct differences are much larger. Asking the reader to choose both the product and the variants reduced mean reward from LL by .1695 [.1360, .2040] and .0971 [.0625, .1303]. Each variant comparison (ML versus MM, AL versus AM and LL versus LM) kept every product choice identical within reader. These intervals measure variability across these training requests, conditional on the chosen rules and models.

Extra previews raised mean reward .0178 [.0055, .0309] and full success by 2.34 percentage points [.51, 4.32]. There were 12 new full successes and three lost. The extra 2,287 actions matter. Use this method as an action-expensive comparator. The 0.9 threshold coincided with exact success for these results. It need not do so on other policies or splits.

**Implementation limits.** All pages showed ten nonempty listings. Three listing titles were shortened per reader arm selecting a product. One additional OLMo option prompt clipped the selected title. No model choice fell back for length or alphabet capacity. In both OLMo listing arms two option values could not be bound to a simulator click. Across modes, 3–9 ambiguous values per 384 games were collapsed by taking the first visible occurrence. For every mode many option selections leave the text unchanged. An unchanged page is insufficient to diagnose an ineffective option since it can update session state. All checkouts were graded from actual session state. Keep these limits in the comparison with [full command generation](527_pre.md). The scripted policies were designed using knowledge from earlier development. They neither improve online nor establish an upper bound.

**Decision.** A method can improve over weak readers simply by avoiding calls to them. Require a comparison against LL, XL, and a learned nonparametric ranker as well as ordinary continual fine-tuning. Use the same successful trajectories for competing write rules. Test whether a learned agent can beat the static procedure, or preserve competence when part of a procedure becomes unusable. An imitation gain over MM alone is insufficient.

Jobs 7846115, 7846129, 7846130, 7846139 and 7846140 collected the successful runs. Jobs 7846133, 7846134, 7846136, 7846141 and 7846142 replayed them. [Paired receipt](../results/program/525/paired/receipt.json) from 7846244. See the [initial launcher correction](524_results.md).
