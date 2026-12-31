"""AgentRewardBench structural inventory. Never fetch judgments or annotations.

The only inputs are the pinned Hub filename/size manifest, the split membership
CSV (task_id, benchmark, split), and the reference implementation's Git tree.
Print count and byte aggregates only, without identifiers or model names.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import PurePosixPath

import requests

REPO = "McGill-NLP/agent-reward-bench"
REV = "b6d17e646009d6cb63d5dd7be78807b680693f61"
CODE = "05899fcfe52c925978944a23920373b7a9c63740"
SPLIT_SHA256 = "42bfeef886c1d7b216d31a6c8e9f7af58a6c4bd4d236df9f230e24c558c2499d"


def get(url):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r


def require(check, detail):
    if not check:
        raise ValueError(detail)


def metadata():
    api = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"
    manifest = get(api).json()
    require(manifest["sha"] == REV, "release revision")
    objects = manifest["siblings"]
    paths = {obj["rfilename"]: obj for obj in objects}
    require(len(paths) == len(objects), "duplicate release path")
    tree = get(f"https://api.github.com/repos/{REPO}/git/trees/{CODE}?recursive=1").json()
    require(tree["sha"] == CODE and not tree["truncated"], "reference tree")
    oids = {obj["path"]: obj["sha"] for obj in tree["tree"]}
    for table in ("data/annotations.csv", "data/splits.csv"):
        require(oids["agent_reward_bench/" + table] == paths[table]["blobId"], "table versions")
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/splits.csv"
    body = get(url).content
    require(hashlib.sha256(body).hexdigest() == SPLIT_SHA256, "split manifest changed")
    reader = csv.DictReader(io.StringIO(body.decode()))
    require(reader.fieldnames == ["task_id", "benchmark", "split"], "unexpected fields")
    rows = list(reader)
    splits = {row["task_id"]: (row["benchmark"], row["split"]) for row in rows}
    require(len(rows) == len(splits), "duplicate split key")
    return paths, splits


def normalize(task):
    return task.replace(".resized", "").replace(".improved", "")


def inventory(paths, splits):
    cleaned, judges, sizes = set(), defaultdict(dict), Counter()
    for name, obj in paths.items():
        path = PurePosixPath(name)
        family = path.parts[0]
        sizes[family] += obj["size"]
        if family not in ("cleaned", "judgments"):
            continue
        _, domain, agent, variant, _ = path.parts
        require(path.suffix == ".json" and not path.stem.endswith("_error"), "unexpected path")
        key = domain, agent, path.stem
        if family == "cleaned":
            require(key not in cleaned, "multiple runs for one candidate key")
            cleaned.add(key)
        else:
            require(key not in judges[variant], "duplicate judgment path")
            judges[variant][key] = obj["size"]
    require(all(set(data) == cleaned for data in judges.values()), "judge support mismatch")
    require(len(judges) == 15 and {"aer", "aerv", "nnetnav", "functional"} <= judges.keys(),
            "unexpected judge inventory")
    rosters, aliases = defaultdict(set), defaultdict(set)
    for domain, agent, raw in cleaned:
        task = normalize(raw)
        benchmark, role = splits[task]
        require(role in ("dev", "test"), "unknown split")
        expected = domain
        if domain == "workarena":
            expected += "_l2" if "l2" in raw.lower() else "_l1"
        require(benchmark == expected, "benchmark join")
        require(agent not in rosters[task], "normalization collision")
        rosters[task].add(agent)
        aliases[task].add(raw)
    require(set(rosters) == set(splits), "split support mismatch")
    common = set.intersection(*rosters.values())
    union = set.union(*rosters.values())
    require({frozenset(s) for s in rosters.values()} == {frozenset(common), frozenset(union)},
            "more than two agent rosters")
    groups = Counter()
    for task, agents in rosters.items():
        benchmark, role = splits[task]
        groups[f"{benchmark}/{role}/T{len(agents)}"] += 1
        require(len(aliases[task]) == (2 if benchmark == "visualwebarena" else 1),
                "unexpected task aliases")
    no_screen = sorted(j for j in judges if j.endswith("-noscreen"))
    require(len(no_screen) == 5, "tree-only configurations")
    direct = set(judges) - {"aer", "aerv", "nnetnav", "functional"}

    def plan(configs, only_four):
        total = 0
        files = 0
        for judge in configs:
            for (_, _, raw), size in judges[judge].items():
                if not only_four or len(rosters[normalize(raw)]) == 4:
                    files += 1
                    total += size
        return {"files": files, "bytes": total}

    plans = {name: {"all": plan(configs, False), "T4": plan(configs, True)}
             for name, configs in [("tree_only", no_screen), ("direct", direct),
                                   ("all_judges", judges)]}
    return dict(dataset_revision=REV, code_revision=CODE, split_sha256=SPLIT_SHA256,
                tasks=len(splits), trajectories=len(cleaned), common_agents=len(common),
                agents=len(union), judge_configurations=len(judges),
                direct_configurations=len(direct), tree_only_configurations=len(no_screen),
                counts=groups, multiple_raw_ids=sum(len(ids) > 1 for ids in aliases.values()),
                raw_directory_bytes=sizes, plans=plans)


if __name__ == "__main__":
    print(json.dumps(inventory(*metadata()), indent=2, sort_keys=True))
