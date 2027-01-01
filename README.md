# Continual learning for language model agents

> [!IMPORTANT]
> **Paper 1 · Current ACL submission choice**
>
> [**One Token of Training Credit Can Decide When a Model Copies the Wrong Program**](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/paper/extensions/training.pdf)
>
> Submit draft D unless a revision earns at least 4/5 overall from both blind reviewers or an Outstanding Paper recommendation. [Decision and review record](paper/safe-submission/README.md) · [Frozen source](https://github.com/shrenikbhansali/agent_replay/tree/safe-submission)

**[Paper 1 · What survives verification?](reviews/v4/next/README.md)** · [New experiments and initial baselines](results/v4/signed_advice/README.md) · [Launch snapshot](results/v4/signed_advice/launch.json)

**[Previous strategy and experiments](reviews/v4/conditional/README.md)** · [Earlier launch](results/v4/award/launch.json)

**[Outstanding Paper campaign](PAPER_V4_CAMPAIGN.md)** · [Spotlight assessment](reviews/v4/campaign/spotlight/README.md) · [Oral and award assessments](reviews/v4/campaign/README.md) · [Field amendment](prereg/v4_recognition_field.md) · [Fit specification](prereg/v4_recognition.json) · [Grid checker](jobs/v4_recognition_plan.py)

**[Initial shortcut proposal](PAPER_V4_SHORTCUT.md)** · [Claude and Codex feasibility reviews](reviews/v4/shortcut/README.md) · [Claude’s new assessment and follow-up](reviews/v4/collection/ceiling/README.md)

**[Earlier collection design](PAPER_V4_COLLECTION.md)** · [Design reviews](reviews/v4/collection/README.md) · [Fit matrix and dataset revisions](prereg/v4_collection.json) · [Scientific rationale](PAPER_V4_OUTSTANDING.md) · [Strategy memos and new analysis](reviews/v4/outstanding/README.md)

**Earlier original manuscripts** · [One Token of Training Credit](paper/one-token/branch.pdf) · [Every Ranking from the Same Answers](paper/every-ranking/matching.pdf)

**Expanded manuscripts** · [Training](paper/extensions/training.pdf) · [Evaluation](paper/extensions/ranking.pdf) · [Results, interpretation and next experiments](paper/extensions/README.md)

**Other papers on `acl-v4`** · [Unseen order](paper/implicit/implicit.pdf) · [Auditing labels from weights](paper/trace/trace.pdf) · [Copying wrong answers](paper/credit/credit.pdf) · [Solver replacement](paper/v4/allocation.pdf)

**Reproduce a result** · [Order audit](demo/order/README.md) · [Public checkpoint audit](demo/preference/README.md) · [Copying test](demo/credit/README.md) · [Allocation test](demo/upgrade/README.md)

**Prior draft** · [Who Benefits from a Better Solver? How Tie-Breaking Shapes Learned Selection](paper/v3/upgrade.pdf) · [Evidence and build guide](paper/v3/README.md)

**[ACL v4 research plan and iteration checklist](PAPER_V4_PLAN.md)** · [Two reviews of v3](reviews/v3/README.md)

**[Reviews and revision history](reviews/README.md)** · [Original replay reviews](reviews/checkin1/README.md) · [Two plans for v2](reviews/v2/README.md)

**Earlier experiments** · [Memory at collection, practice and deployment](directions/assisted-practice/WAVE2.md). On 120 ALFWorld development games both Qwen3-8B students won 115 with help. Without help the same students won 113 and 68. [Matched results and costs](notes/1169_core.md).

**Start with [the direction index](directions/README.md)** to find each paper, study plan, worker, result and earlier draft. [The benchmark plan](directions/BENCHMARK_PLAN.md) records how the team chose tasks and models. The [assisted practice campaign](directions/assisted-practice/README.md) resumed on 23 December. [Checked results](directions/assisted-practice/results/README.md) and [experiment records](directions/assisted-practice/experiments/README.md) track the new work. Older launch instructions describe prior work.

| Manuscript | Read | Evidence |
|---|---|---|
| Who Benefits from a Better Solver? | [V3](paper/v3/upgrade.pdf) | [Evidence](paper/v3/README.md) · [Writing plan](PAPER_V3_PLAN.md) |
| What Do Agents Learn When Both Answers Are Correct? | [V1](paper/selection/selection.pdf) · [V2](paper/v2/selection.pdf) | [V1 evidence](paper/selection/README.md) · [V2 evidence](paper/v2/README.md) |
| How Successful Demonstrations Teach Agents to Defer | [Assistance draft](paper/assistance/assistance.pdf) | [Advice study](paper/assistance/README.md) |
| What Does Replay Teach an Agent to Rely On? | [Original ACL draft](paper/replay/replay.pdf) | [Research guide](directions/replay-calibration/README.md) · [Confirmation report](notes/919_confirmatory_results.md) |
| Identical Answers, Different Mistakes | [Second ACL draft](paper/verified/verified.pdf) | [Research guide](directions/verified-successes/README.md) · [Interactive viewer](paper/verified/reader/explore.html) |

The V3 paper tests how choosing among correct training answers changes the benefit of a solver upgrade. The [earlier Antigravity handoff](ANTIGRAVITY_START_HERE.md) and [selection study](directions/assisted-practice/WAVE7.md) document the path to the first selection draft. See [earlier work](directions/earlier/README.md) for successor learning, agent memory, skill learning and previous trial designs.

The working tree contains internal data and analysis. Follow the [evaluation boundaries](directions/README.md#data-boundaries) when resuming. The dated copies in [the direction folders](directions/) preserve the current writing and point back to the original study records.
