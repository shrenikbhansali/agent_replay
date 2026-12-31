You are taking ownership of Paper 2 of our ACL research campaign. Your objective is to develop this paper into an ambitious, scientifically rigorous submission with genuine ACL Oral / Outstanding Paper potential.

You have substantial autonomy to investigate, experiment, challenge previous assumptions, develop new research directions, launch Slurm jobs, write drafts, obtain independent reviews and iterate.

## 1. Workspace and isolation

We currently have two independent papers under development.

Paper 1 is being managed by another Codex session, which has an active experimental campaign and automated Slurm dispatcher. Do not interfere with it.

The existing worktree is:

/storage/ice1/7/0/sbhansali8/auto/research-acl-v4

Branch: acl-v4
GitHub: https://github.com/shrenikbhansali/agent_replay

Create a NEW branch and worktree from the latest acl-v4 branch.

Suggested branch: acl-v4-ranking
Suggested worktree: /storage/ice1/7/0/sbhansali8/auto/research-acl-ranking

Keep your code, results, manuscripts, experimental plans and tracking ledgers independent. Reuse existing large model weights, environments and datasets through read-only references or symlinks where appropriate.

Commit and push your work regularly to your own branch.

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

Treat their advice as evidence, not authority.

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

Coordinate shared capacity responsibly. Leave sufficient submission slots for Paper 1's rolling dispatcher and its successors.

Use distinct job names, such as rank2-*.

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

First, create the independent branch and worktree.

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

Create a separate experimental ledger and retain all subsequent reviews, plans and manuscript iterations.

Once the plan is developed and independently challenged by both reviewers, proceed autonomously with the experimental campaign.

You do not need to wait for my approval between routine research stages.

## 10. Overall objective

We are aiming for a genuinely ambitious ACL submission that could plausibly contend for an oral presentation or Outstanding Paper recognition.

We have sufficient time to explore multiple hypotheses, pursue high-risk ideas, discard weak directions and iterate.

Do not settle for a paper that simply adds more results to the existing theorem.

The ideal paper discovers something fundamental about how we measure language models, demonstrates consequential implications for real evaluation practice, and gives the research community a better way to evaluate models.

Be ambitious, scientifically skeptical, creative and persistent.

Begin now.
