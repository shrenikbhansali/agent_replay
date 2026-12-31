"""Reproduce a metadata-only archive inventory. No example/row endpoints or file contents.

Run from the checkout with Python 3.10+ and requests:
    python rank2/screen/catalog.py
    python rank2/screen/catalog.py --refresh > /tmp/catalog.candidate.json
Default checks the pinned revisions in catalog.json. Refresh reads current HEADs.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import requests

CATALOG = Path(__file__).with_name("catalog.json")
DATASETS = (
    "allenai/reward-bench", "allenai/reward-bench-results",
    "allenai/reward-bench-2", "allenai/reward-bench-2-results",
    "THU-KEG/RM-Bench", "openbmb/UltraFeedback", "nvidia/HelpSteer2",
    "lmsys/chatbot_arena_conversations", "lmsys/mt_bench_human_judgments",
    "nvidia/AceMath-RewardBench", "nvidia/Scoring-Verifiers",
    "staged-benchmark-2026/StrictPRMBench", "ummeabiha/rm-consistency-to-conformity",
    "Ayush-Singh/RM-Bench-math-Qwen2.5-3B-Instruct-yesno",
    "Ayush-Singh/RM-Bench-math-Skywork-Reward-Llama-3.1-8B-v0.2-normal",
)


def item(repo, sha):
    path = f"https://huggingface.co/api/datasets/{repo}"
    if sha:
        path += "/revision/" + sha
    response = requests.get(path, params={"blobs": "true"}, timeout=40)
    response.raise_for_status()
    manifest = response.json()
    if sha and manifest["sha"] != sha:
        raise ValueError(f"Unexpected revision for {repo}")
    files = manifest["siblings"]
    card = manifest.get("cardData") or {}
    info = card.get("dataset_info") or {}
    result = {
        "revision": manifest["sha"],
        "license_tag": card.get("license"),
        "file_count": len(files),
    }
    if isinstance(info, dict) and info.get("splits"):
        result["card_counts"] = {s["name"]: s["num_examples"] for s in info["splits"]}
        result["card_schema"] = [f["name"] for f in info["features"]]
    if repo.endswith("-results"):
        result["folders"] = dict(Counter(
            f["rfilename"].split("/")[0] for f in files if "/" in f["rfilename"]
        ))
    for prefix in (
        "scripts/orm_eval/acemath_7b_rm/", "scripts/orm_eval/acemath_72b_rm/",
        "pools/bon_candidates/gsm8k_full_500/", "pools/bon_candidates/math500_full_500/",
        "scores/aggregation_sweep_cache/step_scores_cache/",
        "kaggle/scores/phase3/",
    ):
        subset = [f for f in files if f["rfilename"].startswith(prefix)]
        if subset:
            result.setdefault("folder_metadata", {})[prefix] = {
                "files": len(subset),
                "bytes": sum(f["size"] for f in subset),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    refresh = parser.parse_args().refresh
    saved = {} if refresh else json.loads(CATALOG.read_text())
    pins = [None if refresh else saved[d]["revision"] for d in DATASETS]
    with ThreadPoolExecutor(max_workers=3) as executor:
        output = dict(zip(DATASETS, executor.map(item, DATASETS, pins)))
    if refresh:
        print(json.dumps(output, indent=2, sort_keys=True))
    elif output != saved:
        raise SystemExit(f"Mismatch in {[d for d in output if output[d] != saved.get(d)]}")
    else:
        print(f"Metadata verified for {len(output)} dataset repositories")


if __name__ == "__main__":
    main()
