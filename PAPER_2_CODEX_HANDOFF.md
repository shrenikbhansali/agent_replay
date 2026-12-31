# Paper 2 | Persistent Codex research session

You are taking ownership of Paper 2 of our ACL research campaign. Your objective is to develop this paper into an ambitious, scientifically rigorous submission with genuine ACL Oral / Outstanding Paper potential.

You have substantial autonomy to investigate, experiment, challenge previous assumptions, develop new research directions, launch Slurm jobs, write drafts, obtain independent reviews and iterate.

## Operating instructions for the next 12–24 hours

**Work through the full research cycle in persistent mode.** Aim to leave a useful, reproducible result by hour 12. Continue through hour 24 while meaningful work remains and the session permits. Follow any shorter limit I set. Record the UTC start, 12-hour checkpoint and end time in your ledger. Keep the original clock through restarts and context compaction.

**The central question is when a different evaluation design would lead someone to choose a better model.** Try to predict that risk before seeing held-out outcomes, test it on an independent archive and compare ways to reduce it at equal cost. Keep the exact ranking theorem as the starting point. Pursue a stronger question if the evidence points elsewhere.

The following times are targets. Start each step as soon as its inputs are ready. Run independent work in parallel.

| Elapsed time | Work to prioritize | What to leave on disk |
|---|---|---|
| 0–1 h | Set up or resume the worktree. Read the key papers and reviews, locate cached data, check ICE capacity and start a reproducibility check. | Starting commit, evidence inventory, initial hypotheses and ledger |
| 1–3 h | Draft the campaign plan. Send it independently to Claude and Codex. In parallel, screen archives for usable comparisons, test code on development data and assess statistical power. | Review requests, feasibility table, pilot results and a versioned analysis plan |
| 3–8 h | Run the highest-value experiments that pass the feasibility checks. Develop a prediction baseline, compare sources of uncertainty and test a practical intervention. Start any slow model scoring early. | Job IDs, tested code, frozen predictions and the first checked results |
| 8–12 h | Analyze outcomes, check alternative explanations and compare with prior evidence. Decide which claim survives. Push a self-contained checkpoint even if jobs remain active. | Evidence table with uncertainty, at least one interpretable figure, a paper outline or draft, and precise remaining gaps |
| 12–20 h | Follow the strongest unresolved question into independent validation, stress tests or a better method. Write a new manuscript alongside the experiments. | Reproducible analyses, a versioned draft and compiled PDF when supported, plus fresh blind reviews when ready |
| 20–24 h | Check the main claims against primary outputs. Address material review findings, verify the build and prepare a clean restart. | Pushed research snapshot, claim-by-claim assessment, job reconciliation and next actions |

**Keep going after each milestone.** A plan, a submitted queue, a progress update or a first draft is an intermediate result. While jobs or reviews run, work on another experiment, proof, test, figure or manuscript section. When a hypothesis fails, preserve the result and test the best alternative. If all useful work depends on running jobs, wait until the next meaningful check and resume. Avoid busy polling, filler experiments and repeated reviews of unchanged drafts.

If the session is cut short, prioritize preserving the strongest verified result and a resumable state. Reserve the final part of whatever window is available for the handoff in Section 9. A status request from me does not end the campaign unless I ask you to pause or stop.

## 1. Workspace and isolation

We currently have two independent papers under development.

Paper 1 is being managed by another Codex session, which has an active experimental campaign and automated Slurm dispatcher. Do not interfere with it.

The existing worktree is:

/storage/ice1/7/0/sbhansali8/auto/research-acl-v4

Branch: acl-v4
GitHub: https://github.com/shrenikbhansali/agent_replay

Use branch `acl-v4-ranking` in `/storage/ice1/7/0/sbhansali8/auto/research-acl-ranking`.

First inspect `git worktree list`, local branches and the remote. On a fresh start, fetch `origin/acl-v4` and create the new worktree and branch from that revision. Record the base commit. If Paper 2 already exists, resume its branch and worktree, preserving uncommitted work. Read the latest ledger and reconcile queued jobs before submitting anything. Never reset an existing branch or create a duplicate campaign.

Keep your code, results, manuscripts, experimental plans and tracking ledgers independent. Reuse existing large model weights, environments and datasets through read-only references or symlinks where appropriate.

Commit and push coherent checkpoints to `origin/acl-v4-ranking`. Keep `acl-v4`, `main`, the `safe-submission` tag and the reviewed PDFs unchanged. Keep raw archives, weights, private logs and credentials out of Git.

## 2. The paper you own

Title:

Every Ranking from the Same Answers
How Opponents Change Reward Model Evaluation

This is an independent paper about LLM evaluation, reward models, benchmark construction, ranking reliability and downstream model selection.

The current paper establishes that changing how existing correct and incorrect answers are paired can fundamentally change reward-model rankings, while preserving the underlying answers and their marginal counts.

Some particularly important findings:

- On GPQA within Preference Proxy Evaluations (PPE), all 13! rankings of 13 reward models are attainable under the specified score-aware construction.
- Even preserving all 13 released scores can permit every ranking of six additional judges on two tasks.
- Under uniform reassignment, the GPQA runner-up overtakes the leader with probability approximately 1.41 × 10^-6.
- On IFEval, different random opponent assignments change the selected reward model 25.59% of the time.
- When the selected models are used on held-out prompts, their selected answers differ in correctness on 6.91% of rows.
- Three of five tasks show no observed winner switches.
- A subsequent comparison found that resampling selection prompts causes substantially more variation than changing opponents on IFEval.

The distinction between mathematical possibility, realistic probability and downstream consequence is central to the paper.

Verify these findings yourself and understand their precise qualifications.

## 3. Read these materials first

Start with the following files, in order.

### Current and previous manuscripts

- paper/extensions/README.md
- paper/extensions/ranking.pdf
- paper/extensions/ranking/ranking.tex
- All associated ranking manuscript .tex files
- paper/every-ranking/matching.pdf
- paper/matching/

### Reviews and strategic analysis

- reviews/v4/README.md
- reviews/v4/VERSIONS.md
- reviews/v4/comparison/README.md
- reviews/v4/comparison/claude.md
- reviews/v4/comparison/codex.md
- reviews/v4/extensions/README.md
- reviews/v4/extensions/ranking/claude-initial.md
- reviews/v4/extensions/ranking/codex-initial.md
- reviews/v4/matching/ — review the earlier reviews, strategy discussions, technical follow-ups and revision advice
- reviews/v4/DECISIONS.md
- PAPER_V4_OUTSTANDING.md — particularly the section titled "Keep the second paper independent"

### Experimental evidence and infrastructure

- CAMPAIGN_V4.md — relevant ranking, matching, PPE and evaluation studies
- demo/matching/README.md
- results/v4/matching/
- paper/extensions/crossfit.py
- paper/extensions/practice.py
- reviews/v4/extensions/prompt_control.py
- reviews/v4/extensions/prompt-control.json
- prereg/v4_ppe_matching.md
- prereg/v4_pairing.md
- prereg/v4_opponents.md
- prereg/v4_pair_variance.md
- prereg/v4_committee.md
- prereg/v4_swap.md
- Relevant implementation files under src/v4/

There is substantial existing research in the repository. Explore it before proposing redundant experiments.

You do not need to conduct an exhaustive audit of unrelated research directions.

### First parallel workstreams

1. **Reproduce the evidence.** The existing worktree has a PPE cache under `.bench/oral/ppe/`. Check the pinned inputs and use a private working directory for generated files. Follow `demo/matching/GPQA.md` to check the construction and the random reversal calculation. Verify the IFEval comparison against the saved cross-fit and prompt-resampling outputs.
2. **Find a fair independent test.** Inspect the structure of a second public archive before looking at outcomes. Record the number of independent prompts, how many have multiple legal pairings, which model scores are available, and whether downstream correctness can be graded independently. If a dataset supplies only one fixed pair per prompt, explain which other question it can answer. Never manufacture comparability by pairing unrelated prompts.
3. **Test a decision someone could make.** At fixed evaluation cost, would another prompt, another opponent or a different allocation reduce the risk of selecting a worse model? Start with a margin-only baseline, direct resampling and averaging over legal assignments where feasible. Count actual scoring calls, including any extra calls needed for joint judges. Compare winner switches, two-sided grade disagreement and signed accuracy change separately. Evaluate regret against a specified reference on held-out prompts.

Use existing PPE results for development. The IFEval 6.91% grade disagreement coexists with 64.45% mean accuracy for random pairing and 64.77% after averaging. Prompt resampling produced 16.91% disagreement. These comparisons motivate a test of practical value. They do not establish a large loss or an additive variance decomposition. Freeze the data split, estimand, predictions, baselines, costs, exclusion rules and success criteria before opening new confirmation outcomes. If effects are small, quantify when a benchmark winner is reliable and how cheaply that reliability can be established.

## 4. Current reviewer assessment

Both the original and expanded ranking manuscripts received independent blind reviews of:

- Codex: 4/5 overall
- Claude Opus 5.5 High: 3.5/5 overall

Both reviewers preferred the expanded version.

The ranking paper has arguably the strongest mathematical contribution of our two papers. Codex identified potential for borderline Outstanding Paper consideration if the exact constructions become independently verifiable and the downstream selection consequences are characterized more convincingly.

Claude was more concerned about generality, practical significance, reproducibility and whether the pairing effect matters relative to ordinary evaluation uncertainty.

We want to raise BOTH blind reviewer scores to at least 4/5 overall, preferably 4.5 or higher, while maximizing genuine scientific significance.

These scores are proxies for paper quality. Do not optimize superficially for reviewer approval, remove ambitious contributions or narrow the paper simply to avoid objections.

## 5. Research ambition

I want you to think independently about what could transform this into an Outstanding Paper.

The current contribution is interesting, but a skeptical reviewer could potentially dismiss it as an adversarial construction demonstrating that cherry-picking comparisons can manipulate rankings.

We need a substantially deeper and broader scientific contribution that makes that interpretation inadequate.

Some ambitious directions worth considering:

### Direction A — A predictive theory of evaluation instability

Can we predict, before running an evaluation, when opponent selection will materially affect conclusions?

Develop theoretical and empirical accounts of:

- Ranking stability.
- Winner-switch probability.
- Model score covariance.
- Candidate quality and diversity.
- Margin between competing models.
- Benchmark size.
- Opponent assignment.
- Generalization to previously unseen judges and datasets.
- Sampling uncertainty and confidence guarantees.

Can we derive a practically useful criterion that tells researchers when their evaluation is trustworthy?

### Direction B — Evaluation underspecification in realistic benchmarks

Investigate whether apparently equivalent benchmark construction procedures yield substantially different conclusions under realistic, independently motivated choices.

Move beyond adversarial score-aware constructions into plausible benchmark-building workflows.

Examples include:

- Different opponent sampling distributions.
- Hard-negative mining.
- Random negatives.
- Model-generated versus human-generated negatives.
- Different candidate-generator populations.
- Deduplication and filtering.
- Different benchmark sampling conventions.
- Released benchmark versions.
- Ranking aggregation procedures.
- Judge and verifier selection.

Can two defensible evaluation pipelines using effectively the same underlying information recommend different models?

### Direction C — Consequential downstream model selection

Establish when evaluation instability causes researchers or practitioners to make materially worse decisions.

Look beyond disagreement rates.

Measure:

- Expected selection regret.
- Absolute downstream accuracy losses.
- Missed model improvements.
- Reliability of model upgrade recommendations.
- Performance on independent held-out tasks.
- Generalization to new candidate generators.
- Best-of-N selection and reranking.
- Reward models used for test-time scaling.
- Potential consequences for training and post-training.

The strongest version would show that evaluation choices systematically influence which systems researchers build or deploy.

### Direction D — A better evaluation methodology

Can we derive a principled alternative to conventional evaluation that is more reliable at comparable computational cost?

Possible approaches include:

- Averaging over legal opponent assignments.
- Variance-reduced estimators.
- Adaptive opponent selection.
- Robust ranking and confidence intervals.
- Minimax experimental design.
- Efficient approximation of complete comparisons.
- Model-selection-aware evaluation.
- Evaluation protocols that minimize expected downstream regret.

Compare against the strongest existing statistical and practical alternatives.

A valuable outcome would be a procedure that researchers could immediately incorporate into their evaluation pipelines.

### Direction E — A broadly useful community artifact

Consider releasing:

- An evaluation stability auditing toolkit.
- A benchmark reliability report.
- Independently verifiable ranking certificates.
- Reproducible analyses of widely used public benchmarks.
- A library that estimates ranking uncertainty and recommends evaluation designs.

The artifact should address a real scientific or practical need.

### Direction F — Explore alternative big swings

You are not limited to these directions.

Investigate whether there is a larger contribution connecting this work to:

- Benchmark validity.
- Scientific reproducibility.
- Measurement theory.
- LLM-as-a-judge.
- Reward hacking.
- Model evaluation under distribution shift.
- Test-time scaling.
- Benchmark saturation.
- Evaluation-driven homogenization and knowledge collapse.
- How evaluation conventions influence the development of future models.

ACL's theme is Homogenization and Knowledge Collapse in LLMs. Explore connections where they are scientifically justified.

I am particularly interested in discovering whether evaluation conventions systematically favor certain types of models, capabilities or reasoning strategies, and whether those choices influence subsequent model development.

Do not force a theme connection if the evidence does not support it.

## 6. Academic standards

These are strict requirements.

- Use widely recognized academic benchmarks and datasets.
- Demonstrate generality across multiple independent datasets and evaluation settings.
- Use multiple modern model families, including Qwen as an academic experimental model.
- Include strong and competitive baselines.
- Investigate relevant existing literature thoroughly and verify novelty.
- Distinguish theoretical worst cases from empirically likely outcomes.
- Compare the proposed source of instability against other meaningful sources of evaluation uncertainty.
- Use appropriate statistical units, paired comparisons, confidence intervals and prospective validation.
- Preserve negative results and counterexamples.
- Avoid treating development data as independent confirmation.
- Prevent leakage across datasets, model families and experimental selection.
- Preserve existing manuscripts and results.

Potential benchmarks to investigate include PPE, RewardBench, RewardBench 2, RM-Bench, UltraFeedback, HelpSteer2, Chatbot Arena, MT-Bench, IFEval, GPQA, MMLU-Pro, MATH, LiveCodeBench and other appropriate public evaluation archives.

Screen these for suitability. Do not assume that every benchmark supports the same pairing intervention or estimand.

Independent archives and genuinely different evaluation procedures are particularly important.

Qwen is permitted under my research exception for this ICE account. Use it for academic experiments and benchmarking only. Do not use it as a coding or research agent.

## 7. Independent AI reviews and strategizing

Use both Codex and Claude as independent scientific advisers and blind reviewers.

For ALL Claude work, use Claude Opus 5.5 High.

The existing repository contains working review infrastructure, including:

- reviews/v4/review_cli.py
- reviews/v4/packet.py
- reviews/v4/REVIEWER.md
- reviews/v4/branches/outstanding/
- Existing review procedures and manifests.
- The autoresearch framework available on the main branch.

The authenticated Claude executable has previously been available at:

/storage/ice1/7/0/sbhansali8/auto/research-acl-v4/.bench/oral/review4/tools/claude

Reuse the existing authentication and executable if available.

For independent reviews, replace the default system prompt with a custom role emulating a demanding ACL reviewer. Use fresh, isolated sessions, avoid exposing earlier review scores or other agents' opinions, and preserve the review outputs and evaluated manuscript versions.

Before launching the full experimental campaign:

1. Develop your own independent assessment.
2. Ask both Claude and Codex what scientific contribution would warrant an Outstanding Paper nomination.
3. Ask them to challenge our proposed experimental program.
4. Determine whether a successful execution of that program would be sufficient for an oral or Outstanding Paper recommendation.
5. Revise the plan based on their responses and your independent judgment.

Use your own judgment when weighing their advice. Request both critiques early and continue independent work while they run. If a reviewer is unavailable, record the failure, try a bounded recovery and proceed with a documented internal critique and the available feedback. Revisit the missing review later. Never invent a review, silently substitute a Claude model or count a strategy exchange as a blind read.

After substantial results land, repeat this process for new manuscript drafts using genuinely blind first-read reviews.

## 8. Compute and parallelism

You are authorized to launch experiments through Slurm on ICE.

Default to H100s and H200s.

Paper 1 is simultaneously running a large experimental campaign. Its dispatcher is located at:

/storage/ice1/7/0/sbhansali8/auto/research-acl-v4/jobs/v4_award_queue.py

The last observed shared cluster limits were:

- 50 submitted jobs per user.
- 1,920 concurrent requested GPU-minutes.

Verify the current limits and queue before submitting.

Do not interfere with Paper 1's jobs, files, dispatcher, protected datasets or experimental schedule.

Use distinct job names beginning with `rank2-`. Check the entire shared queue before each small batch. Paper 1's dispatcher queues its successor while its current tick still occupies a slot. Leave at least one submission slot free after your batch, allow extra headroom for concurrent submissions and defer during a running `v4-award-tick-*` submission cycle. Never start, stop or edit that dispatcher. Keep compute-intensive work on Slurm.

Record job IDs immediately. Reconcile `squeue`, `sacct`, logs and expected outputs before retrying a failed or ambiguous submission. Verify output completeness before reporting a result. Bound automatic retries and dispatchers, and stop issuing new work at the session deadline. List any legitimate unfinished jobs and how to collect them.

Exploit the fact that Paper 2 can make substantial progress using:

- CPU computation.
- Existing model outputs.
- Cached reward-model scores.
- Statistical simulation.
- Mathematical derivations.
- Combinatorial optimization.
- Existing public archives.

Use GPUs whenever they are scientifically valuable.

Parallelize independent experiments aggressively within available capacity. Implement restartable, checkpointed experiments and automatic dependency management where appropriate.

Scratch storage is shared and has a user quota. Check actual available quota before downloading more models or datasets. Reuse existing assets whenever possible.

There is no artificial compute budget imposed by me beyond the available server resources and the need to coexist with Paper 1.

## 9. Immediate deliverables

First, create or resume the independent branch and worktree.

Then produce a guiding document named:

PAPER_2_OUTSTANDING_CAMPAIGN.md

It should contain:

- Executive assessment of the current paper.
- Inventory of existing evidence and experimental results.
- Analysis of previous Claude and Codex reviews.
- Literature and novelty assessment.
- Strongest potential scientific contributions.
- Competing research directions and hypotheses.
- Specific experiments, datasets, models and baselines.
- Statistical methodology and power considerations.
- Prioritized experimental waves.
- Advancement and abandonment criteria.
- Compute and scheduling strategy.
- Potential paper narratives and titles.
- Outstanding Paper success criteria.
- A persistent checklist for tracking progress.

Maintain `PAPER_2_LEDGER.md` on the Paper 2 branch. Update it after material decisions, submissions and results, and roughly hourly during active work. Keep a short restart summary at the top with the time remaining, latest verified finding, open jobs, current blockers and the next concrete action. For each study record its hypothesis, development or confirmation status, code revision, data version, seeds, command, job IDs, output paths, checks, result and decision. Retain failures and negative findings.

Proceed autonomously through review, experiments, analysis, writing and revision. You do not need to wait for my approval between routine stages. Preserve all subsequent reviews, plans and manuscript iterations. Keep a new draft under a separate paper directory. Verify its tables against saved results and check the rendered PDF before sending it to reviewers.

At 12 hours and again at the end, push a checkpoint and verify the remote commit. Write or refresh `PAPER_2_STATUS.md` with the strongest defensible one-sentence claim, what changed since the reviewed draft, links to evidence and manuscript files, counterexamples, actual review outcomes, unresolved risks, live jobs and precise restart commands. State which claims are confirmed, exploratory or still untested. If the evidence falls short of an oral-level paper, identify the single experiment most likely to change that judgment.

## 10. Overall objective

We are aiming for a genuinely ambitious ACL submission that could plausibly contend for an oral presentation or Outstanding Paper recognition.

We have sufficient time to explore multiple hypotheses, pursue high-risk ideas, discard weak directions and iterate.

Do not settle for a paper that simply adds more results to the existing theorem.

The ideal paper discovers something fundamental about how we measure language models, demonstrates consequential implications for real evaluation practice, and gives the research community a better way to evaluate models.

Be ambitious, scientifically skeptical, creative and persistent.

Begin now.
