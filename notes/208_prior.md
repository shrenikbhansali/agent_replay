# The cost of serving people from an anonymous profile bank

CPU 7788839, before any model-based comparisons. [Plan](208_joint_pre.md) · [Independent reference implementation](../src/cl_visit_prior.py) · [Subset solver](../src/cl_visit_dp.cpp) · [Exact values by schedule](../results/cl/visits/prior/prior.csv) · [Integer sufficient statistics](../results/cl/visits/prior/query.csv) · [Audit](../results/cl/visits/prior/manifest.json).

The solver passes 25 small problems with all arrival permutations and four known solutions. With 20 profiles, each of 192 query schedules optimizes over 1,048,575 nonempty subsets and all admissible yes/no choices. Each per-schedule risk is an exact fraction. When m copies remain, average the minimum summed mistakes over subsets of size m and divide by m. Average these expectations over the 20 visit positions. Repeated copies enter with the correct multiplicity. Profiles are visited in uniformly random order, and the request and override sequence is the same for every person. The anonymous system knows the request sequence in advance.

| Observation or policy | Rejections per 64 calls |
| --- | ---: |
| Optimize independently in each service for each new customer with exact service counts | 5.9544 |
| Same exact joint templates for every visit, discard previous customers' feedback | 2.4680 |
| Joint templates, exploit all visits, exact anonymous optimum | 1.6796 |
| Simulate the optimal policy on 61,440 scheduled visits | 1.6807 |

The former 1.507 value in [200](200_prior.md) uses one service and different permutations of the same 16 prompts. The 5.9544 above is computed on the exact interleavings of this experiment. In 208 the anonymous protocol lets a customer complete all requests before the next begins. Future service decisions and other customers' answers can be very informative. The stronger protocol reduces the optimal anonymous cost by 4.275 mistakes per visit. Even ordinary greedy choice by population frequency conditioned on all previous receipts warrants inclusion as a baseline. This comparison is confined to an idealized roster and truthful responses and does not extend to other scheduling models.
