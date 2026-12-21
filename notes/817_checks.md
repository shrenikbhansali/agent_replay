# Exact retrieval under a deployment budget

21 December 2026, 00:49 UTC · [Six-bank plan](811_pre.md) · [Exhaustive plan](817_pre.md) · [Index](../src/hold811.py) · [Path algorithm](../src/world817.py) · [Receipts 811](../results/program/811/sealed.json) and [817](../results/program/817/sealed.json)

## Six specific banks

Re-encoding the original 100 documents and 900 final queries recovered the complete top-two ranking in every case for E5 and the word baseline. After removing 36 records, a bank contains 196,608 bytes of float32 E5 vectors, plus 11,411–12,286 bytes of demonstration payload when rendered (2,472–2,660 OLMo tokens), lookup identifiers, index metadata and a threshold. These figures exclude the encoder. Its cost and the original training archive remain separate. E5 requests two demonstrations for 397–477 of 800 assessment queries depending on the bank. This is the number of displays. A gated deployment must still look up candidates on every request.

[Prompt preflight](../logs/ed-plan812-7856850.log) and [weight and prompt audit](../logs/ed-check813-7856897.log) checked the full 4,800 routes at both sizes with and without the registry for direct and named specialists. The possible displays per history combine into 3,479–3,491 unique prompts for the two-bank assignments, 5,421 for the six-bank retrieval baseline and 10,042 for the registry baseline. [A synthetic test](../logs/ed-check814-7856923.log) recovers a +72 point known population effect, a +100 point effect on paired skills and zero on the two unaffected groups and two constant-display controls.

## Every permissible paired bank

For each request, descending E5 rank and stopping after the second retained record partitions the 262,144 banks into disjoint sets sharing the same returned pair. [The implementation](../src/world817.py) matched all 10,200 exact small cases, 57,600 comparisons with independent filtering on larger banks, and 4,800 retained E5 rankings previously frozen in 811. The maximum number of possible returned pairs on a single query is 47.

| Population | Query and bank combinations | Distinct assisted prompts | Additional direct prompts |
|---|---:|---:|---:|
| Calibration, 100 | 26,214,400 | 921 | 100 |
| Development, 800 | 209,715,200 | 5,308 | 800 |

For [both model sizes](../logs/ed-branches818-7857078.log), the 6,108 development inputs cost 961,108 tokens for demonstration-only assistance and 3,142,696 with a registry on the assisted branch. The 1,021 calibration inputs cost 166,537 and 545,068. No language model responses enter these counts. A common E5 threshold of 0.818754971 is estimated on the 100 labels under a uniform bank. It gives 80.68% balanced accuracy on the same calibration set. These checks quantify prompt counts and feasibility. They provide no evidence of a success advantage.
