# How well can an assistant do without a personalized starting point?

[Design](200_blind_pre.md) · [solver](../src/cl_blind.py) · [population results](../results/cl/blind_prior/public_summary.csv). CPU 7787688 verified 24 panels of 20 people under 32 possible orders of the 16 requests per panel. Both histories have the same profile counts. Every ideal decision tree was replayed for every possible supported true configuration. Exhaustive search on 16 small problems with all possible actions, including unsupported ones, matched the recursion. Eight cases of all-implicit queries match the optimal rank rule, another eight with full overrides require no errors. CPU 7787687 checked the integration with the first acquisition pair.

|Public service|Most frequent, accuracy|All implicit, frequency errors|Mixed, frequency errors|Mixed, optimal errors|
|---|---:|---:|---:|---:|
|Beverage|20%|2.500|2.028|1.956|
|Movie|25%|2.250|1.843|1.804|
|Hotel|40%|0.800|0.800|0.800|
|Flight|35%|1.800|1.519|1.470|
|Mean|30%|1.838|1.547|1.507|

The left side is a single implicit action. The other columns count total mistakes in a stream. With partial overrides the agent can eliminate more than one candidate on certain rejections and learn something from successful calls. The final column even knows the sequence of future overrides before it acts. All policies in this comparison reset after every customer and service. The paired-history bound of 0.5 is different. It allows a competing policy to know the two possible true profiles for that particular person. These are bounds on two *different information sets*. The latter needs no assumption of anonymity.
