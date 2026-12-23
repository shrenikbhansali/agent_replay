# 1176 · AppWorld requires a full program, often using several apps

[Plan](1176_pre.md) · [Train-only inventory](../results/program/1176/7925627/checked.json) · [Source](../src/apps1176.py).

The 90 training tasks in 30 scenarios have 457 documented endpoints each. The reference programs collectively use 63. Median program length is 51 lines before formatting, with eight API call sites and eight distinct endpoints in the median task. A call site inside a loop can execute multiple times. Seventy-four programs contain for loops. All 90 use dictionary comprehensions. Of the API arguments counted across all programs, 579 refer to variables and 352 use indexing. These counts are from static analysis of the training solutions.

For each task, measure what fraction of its reference endpoints occur in at least one *other* training scenario. Averaging across tasks gives 86.55%, with a median of 87.5%. This is an optimistic inventory overlap. It does not establish that an agent can find the right endpoints or use them correctly. In particular, restricting the agent to the intersection would exclude legitimate solutions. Any learned recommendation should be accompanied by a route to the public documentation.

CPU job 7925627 built the aggregate in a temporary installation of AppWorld 0.1.3.post1 and closed each session. A syntax error stopped job 7925555 before task access. Neither result constitutes model accuracy. Reference code, task-specific API sets, instructions and test reports are not included.
