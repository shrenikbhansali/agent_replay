# Experiments to add to the existing ICE queue

**ICE only.** Continue the original Slurm campaign in `/storage/ice1/7/0/sbhansali8/auto/research`. Add the missing work below as capacity opens on H100s and H200s. Keep current jobs, dependencies and recovery work intact. The A40 cluster has been released for another project. Do not use it for this campaign.

**This is an addendum.** No new rebase, environment setup or queue restart is requested. Use the current ICE queue, receipts, [status log](ANTIGRAVITY_STATUS.md) and verified artifacts to identify what is already covered. The [final transfer record](https://github.com/shrenikbhansali/agent_replay/blob/8ac188a/ANTIGRAVITY_STATUS.md) reports 502 verified runs and lists the original backlog. The [paper memo](PAPER_V3_DIRECTION.md) gives the scientific rationale. This file is sufficient to schedule the additions.

For each item, extend an existing job or analysis if it already covers part of the design. Submit only missing conditions. Record the matching job IDs for work already covered. If scores or adapters are absent on ICE, reconstruct only what is needed, verify the inputs, and distinguish new fits from historical ones.

## 1. Add an independent solver-upgrade experiment first

**Question.** Does the position favored during training determine how much a system gains when one solver improves?

* Use an unused LiveCodeBench slice with documented release dates and isolated executable grading. If reliable execution is infeasible, use an independent arithmetic reserve. Use a separate development source to choose the solver trio, check grading, assess power and ensure both solvers sometimes win. Keep the evaluation set untouched until the design is frozen.
* Train Qwen3-8B and OLMo 3 7B readers with three paired seeds each. Start with First, Last and Equal. On tied examples, First and Last select the first and last passing draft respectively. Match inputs, accepted target multisets per update and all single-winner decisions. Verify those invariants after filtering. Add Logged and Redraw with the same accepted answer to assess a practical intervention.
* Keep an anchor solver fixed. Replace the other solver with a stronger one. Evaluate the same frozen readers, questions and both display orders before and after replacement. Compare to base, each solo solver and a validation-selected simple fallback. Report full-workload accuracy, weaker fixed-order accuracy, success in both orders, unaided performance, invalid outputs and measured cost.
* Precommit the interaction below, the expected sign, paired inference and a forecast using prior conflict sensitivity times the solo solver gain. Compare against zero change, full copying, a pooled slope and the original-pair slope. Clearly separate predictions conditional on target solver scores from predictions made before those scores exist.

For training policy p and slot j, G(p,j) is the change in accuracy after replacing the solver **in the same slot**. The primary interaction in percentage points is

```text
I = [(G(First,1) − G(First,2)) − (G(Last,1) − G(Last,2))] / 2
```

Positive I means the upgrade helps more in the position favored during training. Report all outcomes, including a null or reversal.

## 2. Extend the restored BIRD work

* **Analysis first.** Add I to the [E8.1 analysis](src/exp1314_wave8_solver_upgrade.py). Align item IDs, adapters and seed IDs. From [the transfer snapshot](https://github.com/shrenikbhansali/agent_replay/blob/8ac188a/results/oral/e81_solver_upgrade/summary.json), I is +3.90 pp for Qwen on three common seeds and +4.68 pp for OLMo on seeds 131102–131103. Check these subsets, then report all common seeds. Use 10,000 paired database × seed bootstrap draws, keeping every policy, version and display together. Include individual seeds and leave-one-database-out checks. The existing four-solver order contrast answers a different question.
* **Four solvers.** Confirm that the restored E4/E8 plan includes Logged and plain Redraw (`m1_redraw`) for both readers and seeds 130901–130903. Fill gaps only. In particular, check for OLMo plain Redraw fits and downstream evaluations for seeds 2–3. Reuse verified fits. Replace Granite with Qwen2.5-32B in each slot while keeping all other drafts in place. Include a fixed random permutation schedule. Separate this from the older size-based reordering. Retain verification head and tag controls where available.
* Test whether the apparent gain survives comparison with the best solo solver and strongest executable fallback. Include how many new solver successes produce an additional correct system answer. Use the corrected E4 definitions of F and R.

## 3. Add a second public training workflow

The [Zephyr/H4 DPO study E1.5](prereg/e15_zephyr_h4_dpo.yaml) is already part of the original backlog. Keep one copy. Check that its report covers all preregistered comparisons, including random versus reversed, strict-pair equivalence, RewardBench 2 and Arena. Record consumed row counts and hash the complete paired order.

Add a visible-choice counterpart using [OpenMathReasoning GenSelect](results/oral/e12b_genselect_audit/summary.json). Split by problem. First verify on development data that every rationale reference and selected answer remains valid after reindexing. If valid, compare original versus independently redrawn displays while preserving selected solutions. Test both readers on held-out disagreements, answer correctness and malformed output. If reindexing fails, keep GenSelect observational and use a second preference dataset with recoverable score ties.

## 4. Check the existing holdout plan before evaluation

* Keep TabMWP and transformed-answer reserves sealed until the applicable protocol, hashes, predictions, analysis and controls are committed. If already opened, preserve the original analysis and use a fresh reserve for new claims.
* The [TabMWP sampler](src/exp1315_wave9_tabmwp_h1.py) changed after the pilot. Use versioned adapter and run IDs. Verify the assisted targets actually consumed after filtering and trimming. Complete any missing development controls for Logged, Redraw, unaided mix and both, across capped and natural supervision. Match cost, log actual loss weights and keep the tag arm secondary.
* A TabMWP-trained reader and the Phi/Granite pair have seen this setting in development. For a joint transfer claim add a distinct, already-frozen out-of-domain reader and a new solver pair unused in development for that test. Freeze all shared-reserve protocols before a single opening.

## 5. Add a continual-learning test as capacity permits

Compare mixed supervision with pure ties. Switch the selection rule halfway through training and include a no-switch control. Test old and new questions after each block. Use independent starting checkpoints for clean-reward GRPO. Expand beyond a pilot if the result changes final task success, then replicate in a second domain.

## Reporting

Keep [status](ANTIGRAVITY_STATUS.md) current with coverage, Slurm IDs, dependencies and blockers. Add verified results, intervals and negative findings to the [ledger](RESULTS_LEDGER.md). Push versioned protocols, code, manifests and privacy-checked summaries. Keep raw data, generations and weights private. Use Qwen only as a research subject. Leave the manuscript unchanged during this work.
