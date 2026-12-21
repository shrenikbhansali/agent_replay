# Using current errors to allocate practice

[Design](365_pivotal_pre.md) · [Prior observation](361_results.md) · [Policy](../src/pivotal.py) · [Independent replay](../src/pivotgrade.py) · [Tables](../results/skills/graphs/)

The adaptive policy checks the next model on four disjoint panels of 48 prior successes each. After each panel it allocates 384 comparisons between tool and link skills using the number of examples each skill could rescue in isolation. The three fixed controls do not require these checks. They draw comparable examples with identical availability at each round, using the same underlying random variables as the adaptive policy. Every arm has 1,536 training comparisons. These are learning decisions from the archived positives only.

The table gives percentages of exactly correct plans and paired differences in points, with 95% tool-set bootstrap intervals on the development split conditional on the archive, draw and seed 3651. Fixed fractions are the fraction of practice devoted to tools. The quota is the resulting count of tool comparisons for the adaptive learner. Extra tokens measure the four panels.

| Domain and learner | 25% | 50% | 83% | Adaptive | Quota | Extra tokens | Adaptive − 50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| HF 1B | 28.97 | 31.08 | 33.76 | 32.63 | 978 | 313,909 | +1.55 [−0.13, 3.24] |
| HF 7B | 35.16 | 37.83 | 38.82 | 37.83 | 854 | 313,909 | 0.00 [−1.86, 1.82] |
| HF 13B | 42.05 | 44.44 | 46.13 | 44.44 | 832 | 313,909 | 0.00 [−2.03, 1.97] |
| MM 1B | 39.26 | 41.57 | 38.80 | 40.88 | 735 | 273,369 | −0.69 [−3.92, 2.57] |
| MM 7B | 57.04 | 57.51 | 52.42 | 54.73 | 745 | 273,369 | −2.77 [−5.14, −0.46] |
| MM 13B | 59.12 | 61.43 | 59.35 | 63.28 | 766 | 273,369 | +1.85 [−0.45, 4.11] |

The adaptive rule failed. It wins one point-estimate comparison against all three controls, on MM 13B, where the interval versus the even split still includes zero. In HF the largest tool quota gives the best exact plan score at every size, while MM favors the even split among the fixed options at every size. The quota alone does not explain the earlier sign reversal. The policy measures how often each skill stands in the way of task completion. Learning efficiency, shared representations and changes in task difficulty can all affect what happens after the practice decision.

Look for files beginning with **decide365**. The suffixes cost, states, cases and groups contain individual run costs, per-round decisions, final observations and paired intervals respectively. Results include tool recall as an exact set and edge selection given that set.
