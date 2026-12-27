# Research directions

**Current research** · [V3 paper](../paper/v3/upgrade.pdf) · [Reviews and revision history](../reviews/README.md) · [Reproduction](../paper/v3/README.md)

**Selection drafts** · [Campaign summary and transfer to Antigravity](../ANTIGRAVITY_START_HERE.md) · [What agents learn from correct ties](assisted-practice/WAVE7.md) · [V1](../paper/selection/selection.pdf) · [V2](../paper/v2/selection.pdf)

**Earlier lead** · [Which source will an agent follow?](assisted-practice/WAVE5.md) · [Working paper](../paper/assistance/assistance.pdf) · [The advice an agent learns to take](assisted-practice/WAVE4.md) · [Three-seed transfer](../notes/1198_qrepeat.md) · [Sampling limitation](../notes/1204_initial.md) · [Published interactive panels](../notes/1202_design.md) · [Published program panels](../notes/1209_pre.md). The earlier direction map below preserves our starting assumptions.

**23 December 2026 · Resumed.** [Active comparison](assisted-practice/README.md) · [New results](assisted-practice/results/README.md) · [Prior work memo](PRIOR_WORK_FOR_NEXT_WAVE.md) · [Recommended comparison and benchmark plan](BENCHMARK_PLAN.md) · [Open experiments at the pause](PAUSE.md) · [First reviews](../CHECKIN1_SYNTHESIS.md) · [Later independent review](../reviews/verified-successes/AG_INDEPENDENT_REVIEW.md) · [Original campaign](../CAMPAIGN.md) · [Second campaign](../CAMPAIGN_2.md)

**Historical decision before assisted practice.** Both developed papers are worth keeping. Neither has yet established the central effect on the required Qwen and OLMo panel with standard end-to-end benchmark scores. The proposed next comparison asks which gains learned from success survive a change of memory or harness. The map experiments give a controlled way to investigate the mechanism if the effect matters in those benchmarks.

## Choose a direction

| Direction | What is here | Decision at the pause |
|---|---|---|
| [Assisted practice](assisted-practice/README.md) | Studies 1153 onward, ALFWorld training and deployment, WebShop, AppWorld environment validation | Active. Separate the value of the demonstrations from the value of displaying assistance while practicing. |
| [Replay and calibration](replay-calibration/README.md) · [40-page PDF](replay-calibration/drafts/replay.pdf) | Original ACL draft, archived sources and links to earlier versions, display dependence, archive calibration, Study 919 | Preserve the confirmed result. Test whether calibration changes native task completion. |
| [Learning from verified answers](verified-successes/README.md) · [35-page PDF](verified-successes/drafts/verified.pdf) | Second ACL draft, archived sources, [interactive viewer](../paper/verified/reader/explore.html), maps, dialogue, trains | Strongest controlled evidence for what identical correct answers leave unspecified. Standard task transfer is open. |
| [Memory, model and harness](memory-and-harness/README.md) | Retained episodes, weight updates, live feedback, retry, changing procedures | First comparison to prioritize. Does a gain move with the weights, the stored experience, or the procedure? |
| [Self-training and distillation](self-training/README.md) | The first review branch, successive practice waves, learning with less help, tool selection and arguments | Keep the strongest alternative to ordinary replay and test it on whole tasks. |
| [Interface transfer](interface-transfer/README.md) | The other review branch, released checkpoints, unfamiliar menus, revised schemas, BFCL and booking tests | Essential external check. A failed stopping policy and weak transfer are real limitations. |
| [Error transmission](error-transmission/README.md) | Two generations of learners, single attempts, matched answers, wording controls | Highest upside if a teacher-specific pattern persists on new benchmark tasks. |
| [Optimizer state](optimizer-state/README.md) | One-example interventions, training order, forecasts, optimizer exchanges and restarts | Mechanistic explanation for a demonstrated effect. Sensitivity to order needs replication. |
| [Earlier work](earlier/README.md) | Successor teaching, skills, retrieval, correction, deployment trials and earlier methodological drafts | Recovery point for the work preceding the two ACL drafts. |

These are overlapping research questions. Two guides linking to a study count as one source of evidence. The archive at the pause had two full ACL drafts. The [assistance](../paper/assistance/assistance.pdf) and [selection](../paper/selection/selection.pdf) papers were written subsequently.

## Recover the work

1. Each direction has a short guide, a `drafts/` folder, an `experiments/` index and a `results/` index. Start with the guide for the most informative result and its strongest counterexample. The indexes are a wider filename-based inventory through Study 1152. A numbered entry can be a design, literature note, correction, test or analysis.
2. The two ACL folders and the earlier archive contain dated copies of the PDFs, source ZIPs and SHA-256 lists. From one of those `drafts/` folders run `sha256sum -c SHA256SUMS`. Extract a source ZIP into a separate empty directory. Paths begin at `paper/`. It preserves the source material at this pause, including edits newer than a PDF. No PDF was rebuilt. Original training data, external dependencies and runtimes stay in the shared workspace.
3. Use the linked live paper directory for normal builds. All existing notes, code, results, logs, training artifacts and manuscripts remain where the workers expect them. These linked records can change. The small snapshots are local recovery copies on the same filesystem. They provide no protection against loss of that filesystem.
4. For recent work, `experiments/batches.tsv` connects workers to submitted designs and log directories. Its paths are relative to `research/`. Workers may serve multiple studies. Check the exact arguments in the manifest and match the receipts to the study's verified files. Study numbers and Slurm batch tags have different meanings. A directory or a submitted command alone does not establish a result.
5. From `research/`, `python3 -B directions/index_studies.py` checks for stale tables. After reviewing new study assignments, `--write` regenerates the tables only. This reads filenames and job manifests without opening benchmark data or trial results. [Working draft build guide](../paper/verified/README.md) · [Original status](../PAPER_STATUS.md) · [Historical cleanup record](../notes/CLEANUP_LEDGER.md).

## Data boundaries

The user resumed the campaign after the [pause](PAUSE.md). The new work uses ax batches. Older handoffs and queued instructions remain historical. Reconcile receipts before repeating work. In particular, keep the [forecast comparison](../notes/1116_pre.md) blind according to its plan.

Keep the historical 265, 878 and 919 evaluations out of development. Study 919 was evaluated once for the original claims. Its confirmation does not extend to the new paper. Respect the [936 proposal](../notes/936_fresh_lock_proposal.md), [BFCL split](../notes/940_split.md), [SGD allocation](../notes/942_pre.md), [retail split](../notes/952_pre.md), [SQL allocation](../notes/971_pre.md), [MultiWOZ split](../notes/990_pre.md) and [TicketTalk split](../notes/1016_pre.md). Keep unallocated data and official evaluation splits closed. A future locked evaluation is a separate decision. No data were allocated or evaluated to make this index.

## Working notes

[Research decision history](../CX_DIRECTION.md) · [Related work](../notes/CX_RELATED.md) · [Benchmark audit](../BENCHMARK_AUDIT.md) · [Study log](../notes/CX_SESSION.md) · [First review](../reviews/checkin1/agent1.md) · [Second review](../reviews/checkin1/agent2.md) · [Companion plan](../reviews/checkin1/Replay_Research_Plan.pdf)
