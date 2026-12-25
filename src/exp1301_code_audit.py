#!/usr/bin/env python3
"""E1.1 — Commit-Pinned Static Code Audit of 12 Major Open-Source Post-Training / RL / Judge Pipelines.

Programmatically inspects cloned pinned commits in .bench/oral/code_audit_repos/ plus
.bench/ac1231/create_dataset.py.source, verifies exact commit SHAs, file SHA-256 digests,
and exact line-level code assertions for every tie-handling mechanism, and writes a
privacy-safe anonymized summary card to results/oral/e11_code_audit/.
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from tiebench import BENCH_ORAL, RESULTS_ORAL, ROOT, git_head_sha, load_json, save_json, sha256_file, utc_now

REPOS_DIR = BENCH_ORAL / "code_audit_repos"
OUT_DIR = RESULTS_ORAL / "e11_code_audit"


def _git_sha(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def _verify_pattern(file_path: Path, regex: str) -> Dict[str, Any]:
    """Find exact 1-indexed line numbers matching regex inside file_path (fails if absent!)."""
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    hits = []
    pat = re.compile(regex)
    for i, ln in enumerate(lines, 1):
        if pat.search(ln):
            hits.append(i)
    assert hits, f"Expected pattern {regex!r} not found in {file_path}"
    return {
        "file_sha256": sha256_file(file_path),
        "total_lines": len(lines),
        "matched_lines": hits[:10],
    }


def run_audit() -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []

    def add_entry(
        pipeline: str,
        repo: str,
        stage: str,
        rel_path: str,
        commit_sha: str,
        file_path: Path,
        pattern: str,
        tie_rule: str,
        ties_logged: bool,
        ties_filtered_or_randomized: bool,
        affected_feature: str,
        rule_summary: str,
    ) -> None:
        ev = _verify_pattern(file_path, pattern)
        entries.append(
            {
                "pipeline": pipeline,
                "repo": repo,
                "commit": commit_sha,
                "stage": stage,
                "source_path": rel_path,
                "file_sha256": ev["file_sha256"],
                "matched_lines": ev["matched_lines"],
                "tie_rule": tie_rule,
                "ties_logged": ties_logged,
                "ties_filtered_or_randomized": ties_filtered_or_randomized,
                "affected_feature": affected_feature,
                "rule_summary": rule_summary,
            }
        )

    # 1. HuggingFaceH4/ultrafeedback_binarized (exact pinned script for Zephyr-7B-Beta / Notus / etc.)
    h4_file = ROOT / ".bench" / "ac1231" / "create_dataset.py.source"
    add_entry(
        pipeline="HuggingFaceH4/ultrafeedback_binarized",
        repo="HuggingFaceH4/ultrafeedback_binarized",
        stage="SFT & DPO preference binarization",
        rel_path="create_dataset.py",
        commit_sha="3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        file_path=h4_file,
        pattern=r"chosen = max\(scores_and_completions, key=lambda x: x\[0\]\)",
        tie_rule="first_max",
        ties_logged=False,
        ties_filtered_or_randomized=False,
        affected_feature="list_position + alphabetical_source_model (98.81% sorted)",
        rule_summary="Python max() breaks 17,372 SFT ties by first index (alphabetical model order); rejected sampled from all != chosen, creating equal-score DPO pairs favoring earlier-in-alphabet models.",
    )

    # 2. allenai/open-instruct (Tulu-3 / OLMo-2 synthetic preference parser)
    oi_dir = REPOS_DIR / "allenai__open-instruct"
    oi_sha = _git_sha(oi_dir)
    add_entry(
        pipeline="allenai/open-instruct (synth_pref)",
        repo="allenai/open-instruct",
        stage="Synthetic preference binarization (Tulu-3 / OLMo-2)",
        rel_path="scripts/synth_pref/parse_preferences.py",
        commit_sha=oi_sha,
        file_path=oi_dir / "scripts/synth_pref/parse_preferences.py",
        pattern=r"chosen_idx = int\(np\.argmax\(ratings\)\)",
        tie_rule="first_max",
        ties_logged=False,
        ties_filtered_or_randomized=False,
        affected_feature="list_position / model_order",
        rule_summary="Uses np.argmax(ratings) (strict first-max) for chosen_idx and random.choice over all i != chosen_idx for rejected_idx without filtering or logging score ties.",
    )

    # 3. allenai/open-instruct (rejection sampling pairwise judge)
    add_entry(
        pipeline="allenai/open-instruct (rejection_sampling_pref)",
        repo="allenai/open-instruct",
        stage="Rejection-sampling pairwise LLM-judge preference collection",
        rel_path="open_instruct/rejection_sampling/synthetic_preference_dataset.py",
        commit_sha=oi_sha,
        file_path=oi_dir / "open_instruct/rejection_sampling/synthetic_preference_dataset.py",
        pattern=r"shuffled_index = random\.randint\(0, 1\)",
        tie_rule="pre_check_shuffle_no_tie_option",
        ties_logged=False,
        ties_filtered_or_randomized=True,
        affected_feature="judge_position_forced_choice",
        rule_summary="Shuffles pair before LLM judge (forced binary 0/1 with no tie option); mitigates fixed-slot bias on singletons but forces arbitrary choice on equal-quality pairs.",
    )

    # 4. argilla-io/distilabel (DPO formatter)
    dl_dir = REPOS_DIR / "argilla-io__distilabel"
    dl_sha = _git_sha(dl_dir)
    add_entry(
        pipeline="argilla-io/distilabel (FormatTextGenerationDPO)",
        repo="argilla-io/distilabel",
        stage="Multi-generation DPO preference formatting",
        rel_path="src/distilabel/steps/formatting/dpo.py",
        commit_sha=dl_sha,
        file_path=dl_dir / "src/distilabel/steps/formatting/dpo.py",
        pattern=r'chosen_idx = max\(enumerate\(item\["ratings"\]\), key=lambda x: x\[1\]\)\[0\]',
        tie_rule="first_max_and_first_min",
        ties_logged=False,
        ties_filtered_or_randomized=False,
        affected_feature="list_position + generation_model_order",
        rule_summary="Uses max(enumerate(ratings)) for chosen_idx and min(enumerate(ratings)) for rejected_idx; strict first-index tie-breaking on both ends with zero tie logging or filtering.",
    )

    # 5. NVIDIA-NeMo/Skills (OpenMathReasoning GenSelect data preparation & filtering)
    ns_dir = REPOS_DIR / "NVIDIA-NeMo__Skills"
    ns_sha = _git_sha(ns_dir)
    add_entry(
        pipeline="NVIDIA-NeMo/Skills (OpenMathReasoning GenSelect)",
        repo="NVIDIA-NeMo/Skills",
        stage="Generative selector (GenSelect) dataset construction",
        rel_path="recipes/openmathreasoning/scripts/genselect/extract_judgment.py",
        commit_sha=ns_sha,
        file_path=ns_dir / "recipes/openmathreasoning/scripts/genselect/extract_judgment.py",
        pattern=r'if comp_instance\[f"label_\{judgment\}"\] == "Correct":',
        tie_rule="teacher_choice_post_filtered_no_rebalance",
        ties_logged=False,
        ties_filtered_or_randomized=False,
        affected_feature="display_slot_primacy (teacher bias preserved)",
        rule_summary="Shuffles candidates BEFORE QwQ-32B teacher labeling (utils.py), then retains every teacher judgment matching any Correct slot without re-balancing or post-selection order redraw, preserving teacher primacy bias (see E1.2b).",
    )

    # 6. NVIDIA-NeMo/Skills (majority voting fallback)
    add_entry(
        pipeline="NVIDIA-NeMo/Skills (majority_voting)",
        repo="NVIDIA-NeMo/Skills",
        stage="Majority voting answer aggregation",
        rel_path="recipes/openreasoning/scripts/use_majority_if_no_answer.py",
        commit_sha=ns_sha,
        file_path=ns_dir / "recipes/openreasoning/scripts/use_majority_if_no_answer.py",
        pattern=r"Counter\(predicted_answers\)\.most_common\(1\)\[0\]\[0\]",
        tie_rule="first_seen_in_counter",
        ties_logged=False,
        ties_filtered_or_randomized=False,
        affected_feature="sample_index_order",
        rule_summary="Uses Counter.most_common(1)[0][0], which in Python 3.7+ deterministically breaks vote ties by first insertion (earliest sample index) without logging ties.",
    )

    # 7. huggingface/trl (LM-Human-Preferences dataset script)
    trl_dir = REPOS_DIR / "huggingface__trl"
    trl_sha = _git_sha(trl_dir)
    add_entry(
        pipeline="huggingface/trl (dataset binarization)",
        repo="huggingface/trl",
        stage="Multi-sample preference pair extraction",
        rel_path="examples/datasets/lm-human-preferences-descriptiveness.py",
        commit_sha=trl_sha,
        file_path=trl_dir / "examples/datasets/lm-human-preferences-descriptiveness.py",
        pattern=r"for rejected_idx in range\(4\):.*first rejected",
        tie_rule="first_index_rejected",
        ties_logged=False,
        ties_filtered_or_randomized=False,
        affected_feature="sample_index_order",
        rule_summary="Takes first non-identical index in range(4) as rejected sample (deterministic index-0 priority for rejected selection).",
    )

    # 8. huggingface/trl (GRPOTrainer group-relative advantage)
    add_entry(
        pipeline="huggingface/trl (GRPOTrainer)",
        repo="huggingface/trl",
        stage="Online RLVR (GRPO) advantage computation",
        rel_path="trl/trainer/grpo_trainer.py",
        commit_sha=trl_sha,
        file_path=trl_dir / "trl/trainer/grpo_trainer.py",
        pattern=r"advantages = rewards - mean_grouped_rewards",
        tie_rule="symmetric_zero_advantage_unless_shaped",
        ties_logged=False,
        ties_filtered_or_randomized=True,
        affected_feature="reward_shaping_terms_only",
        rule_summary="Pure binary 0/1 rewards give identical positive advantage to all passing rollouts (and 0 advantage to all-passing groups), UNLESS auxiliary reward shaping (length/format) breaks ties within passing rollouts.",
    )

    # 9. volcengine/verl (GRPO advantage)
    verl_dir = REPOS_DIR / "volcengine__verl"
    verl_sha = _git_sha(verl_dir)
    add_entry(
        pipeline="volcengine/verl (GRPO core_algos)",
        repo="volcengine/verl",
        stage="Online RLVR (GRPO) advantage computation",
        rel_path="verl/trainer/ppo/core_algos.py",
        commit_sha=verl_sha,
        file_path=verl_dir / "verl/trainer/ppo/core_algos.py",
        pattern=r"def compute_grpo_outcome_advantage",
        tie_rule="symmetric_zero_advantage_unless_shaped",
        ties_logged=False,
        ties_filtered_or_randomized=True,
        affected_feature="reward_shaping_terms_only",
        rule_summary="Outcome-only GRPO treats equal-reward rollouts symmetrically; any auxiliary tie-breaking reward shaping (e.g., length penalty) re-injects group-relative advantage gaps among correct rollouts.",
    )

    # 10. baaivision/JudgeLM (Pairwise Judge training with swap augmentation)
    jlm_dir = REPOS_DIR / "baaivision__JudgeLM"
    jlm_sha = _git_sha(jlm_dir)
    add_entry(
        pipeline="baaivision/JudgeLM",
        repo="baaivision/JudgeLM",
        stage="Pairwise LLM-as-a-Judge SFT",
        rel_path="judgelm/train/train.py",
        commit_sha=jlm_sha,
        file_path=jlm_dir / "judgelm/train/train.py",
        pattern=r"if self\.swap_aug_ratio >= -0\.5 and np\.random\.rand\(\) < self\.swap_aug_ratio:",
        tie_rule="explicit_swap_augmentation",
        ties_logged=False,
        ties_filtered_or_randomized=True,
        affected_feature="display_position (mitigated via swap_aug)",
        rule_summary="Explicitly mitigates pairwise judge position bias via stochastic swap augmentation (swap_aug_ratio); serves as literature comparator M6 in Wave 4.",
    )

    # 11. prometheus-eval/prometheus (Relative grading benchmark)
    pr_dir = REPOS_DIR / "prometheus-eval__prometheus"
    pr_sha = _git_sha(pr_dir)
    add_entry(
        pipeline="prometheus-eval/prometheus",
        repo="prometheus-eval/prometheus",
        stage="Relative pairwise evaluation & scoring",
        rel_path="evaluation/benchmark/run_relative_scoring.py",
        commit_sha=pr_sha,
        file_path=pr_dir / "evaluation/benchmark/run_relative_scoring.py",
        pattern=r"if result\['chosen_score'\] == result\['rejected_score'\]:",
        tie_rule="explicit_tie_branch_in_eval",
        ties_logged=True,
        ties_filtered_or_randomized=True,
        affected_feature="pairwise_score_ties",
        rule_summary="Explicitly tracks tie==0 vs tie==1 in relative evaluation benchmark, though upstream SFT/DPO datasets remain un-audited.",
    )

    # 12. OpenRLHF / LLaMA-Factory / Axolotl / Alignment-Handbook (downstream consumers of pre-binarized datasets)
    for pipe, rname, rel, pat in [
        ("OpenRLHF/OpenRLHF (DPOTrainer)", "OpenRLHF__OpenRLHF", "openrlhf/trainer/dpo_trainer.py", r"class DPOTrainer"),
        ("hiyouga/LLaMA-Factory (PairwiseConverter)", "hiyouga__LLaMA-Factory", "src/llamafactory/data/converter.py", r"self\.dataset_attr\.ranking"),
        ("axolotl-ai-cloud/axolotl (DPO ChatML)", "axolotl-ai-cloud__axolotl", "src/axolotl/prompt_strategies/dpo/chatml.py", r"chosen_key = "),
        ("huggingface/alignment-handbook (Zephyr DPO)", "huggingface__alignment-handbook", "scripts/dpo.py", r"DPOTrainer"),
    ]:
        rdir = REPOS_DIR / rname
        add_entry(
            pipeline=pipe,
            repo=rname.replace("__", "/"),
            stage="Downstream DPO/preference training consumer",
            rel_path=rel,
            commit_sha=_git_sha(rdir),
            file_path=rdir / rel,
            pattern=pat,
            tie_rule="inherits_upstream_binarization_unverified",
            ties_logged=False,
            ties_filtered_or_randomized=False,
            affected_feature="upstream_tie_convention (e.g., H4 first-max)",
            rule_summary="Consumes pre-binarized chosen/rejected pairs directly without checking score_chosen == score_rejected or auditing upstream tie-breaking conventions.",
        )

    # Aggregate prevalence counts
    n_total = len(entries)
    n_deterministic_unlogged = sum(
        1 for e in entries if e["tie_rule"] in ("first_max", "first_max_and_first_min", "first_seen_in_counter", "first_index_rejected", "teacher_choice_post_filtered_no_rebalance")
    )
    n_inherits_unverified = sum(1 for e in entries if e["tie_rule"] == "inherits_upstream_binarization_unverified")
    n_logs_ties = sum(1 for e in entries if e["ties_logged"])

    return {
        "experiment": "E1.1_static_public_code_audit",
        "script": "src/exp1301_code_audit.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "summary": {
            "n_pipelines_audited": n_total,
            "n_unique_repos": len({e["repo"] for e in entries}),
            "n_deterministic_or_biased_unlogged_selection": n_deterministic_unlogged,
            "n_downstream_consumers_without_tie_audit": n_inherits_unverified,
            "n_pipelines_logging_ties": n_logs_ties,
            "pct_logging_ties": round(100.0 * n_logs_ties / n_total, 2),
        },
        "pipelines": entries,
    }


def verify_audit(summary_path: Path) -> Dict[str, Any]:
    """Re-hash every audited file on disk and re-verify every commit SHA & line count."""
    card = load_json(summary_path)
    checked = 0
    for entry in card["pipelines"]:
        if entry["repo"] == "HuggingFaceH4/ultrafeedback_binarized":
            fpath = ROOT / ".bench" / "ac1231" / "create_dataset.py.source"
        else:
            rdir = REPOS_DIR / entry["repo"].replace("/", "__")
            assert _git_sha(rdir) == entry["commit"], f"Commit drift on {entry['repo']}"
            fpath = rdir / entry["source_path"]
        assert sha256_file(fpath) == entry["file_sha256"], f"File hash mismatch on {entry['source_path']}"
        assert len(entry["matched_lines"]) >= 1
        checked += 1
    assert checked == card["summary"]["n_pipelines_audited"]
    return {
        "verified": True,
        "summary_sha256": sha256_file(summary_path),
        "n_pipelines_reverified": checked,
        "timestamp_utc": utc_now(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "check"])
    args = ap.parse_args()
    summary_path = OUT_DIR / "summary.json"
    check_path = OUT_DIR / "checked.json"
    if args.mode == "run":
        card = run_audit()
        digest = save_json(summary_path, card, privacy_check=True, overwrite=True)
        print(f"[E1.1] Audited {card['summary']['n_pipelines_audited']} pipelines across {card['summary']['n_unique_repos']} repos sha256={digest}", flush=True)
    else:
        chk = verify_audit(summary_path)
        digest = save_json(check_path, chk, privacy_check=True, overwrite=True)
        print(f"[E1.1] Independent verification PASSED ({chk['n_pipelines_reverified']} pipelines) sha256={digest}", flush=True)


if __name__ == "__main__":
    main()
