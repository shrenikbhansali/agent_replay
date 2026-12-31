"""Pin MIST25 OEG and XLSum raw annotation and judge files. No score analysis.

Usage from the repository root: python -m rank2.mist_stage --fetch
Run without --fetch to verify the cache and regenerate the private inventory.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
import tempfile
import time
import urllib.request

REVISION = "5d5426360140e41de33ca9f1ffff6368c73a9a11"
BASE = f"https://raw.githubusercontent.com/wmt-conference/wmt25-mist/{REVISION}/"
# GET https://api.github.com/repos/wmt-conference/wmt25-mist/git/trees/
# 5d5426360140e41de33ca9f1ffff6368c73a9a11?recursive=1
# Git blob id, exact byte count, release path. Exclude humeval_aggregated and MT.
_FILES = """
9bca5c0a55d34ea7ceae03638974e1a3e9c8606a 37257112 data/submissions/GPT-4.1.json
ab7bd6799b32bd9ac22719bcba08c1a9859606a0 40573894 data/submissions/Gemini-2.5-Pro.json
ffe5e149c337713db9e1b13181ad8c2776ecd7ac 38285419 data/submissions/Llama-3.1-8B.json
4991d564c2504e04e69e889c4df070d8fc5f314d 31991302 data/submissions/Qwen2.5-7B.json
239ab9d0fe617bd8af7d1e9214bf131ed76a02b3 23994112 data/humeval/oeg.json
5f42a2fc72b7bec929a7cd8c528c66a46cee6493 22986408 data/humeval/xlsum.json
54674ff961afa5edfbb1f0a110998e2f0241dff1 4704288 data/submissions_judge_oeg/AyaExpanse-32B.json
7631f5bbc3d9fd05b78398423d060aad6e686a5d 4702768 data/submissions_judge_oeg/AyaExpanse-8B.json
1fe6282a93944537070f4eb414ef55624f76cb26 4618248 data/submissions_judge_oeg/Claude-4.json
6dd4908e157720fc12ed6dad26d8305eafb1f408 4704384 data/submissions_judge_oeg/CommandA.json
6f1b58bbcfd2057e8420aa180af077f73e5eeba4 4704279 data/submissions_judge_oeg/CommandR7B.json
842f3feafcebe900ef63359bc9ad25514e05d704 4612912 data/submissions_judge_oeg/DeepSeek-V3.json
661a26f361efbe2b4dce1a6915b7fef2e858eed4 4611379 data/submissions_judge_oeg/GPT-4.1.json
849e1503b800f5e3e64de95e1d849e6acda21436 4615034 data/submissions_judge_oeg/Llama-3.1-8B.json
64fef1b110f7a8d55a12e373367b02cf63c8e128 4612361 data/submissions_judge_oeg/Llama-4-Maverick.json
80c5231a0b9503fc75e18528ac112f75eeaa37f0 4620095 data/submissions_judge_oeg/Mistral-7B.json
b9b977d4b41b7826c2972c1c5dd6e8fd9a246e03 4612386 data/submissions_judge_oeg/Mistral-Medium.json
575559e670b2b1ace02f0718ae9fcc05e7c21296 4615965 data/submissions_judge_oeg/Qwen2.5-7B.json
54b3a8035c4ad5b694aa9a21c9e9e8c9c80c519d 4615726 data/submissions_judge_oeg/Qwen3-235B.json
725d6224c817b5055c76d8f685f3bb72badeff9e 9322151 data/submissions_judge_xlsum/AyaExpanse-32B.json
6112cc7bb11aea2e2a98c1f7f5a22036693c415c 9327881 data/submissions_judge_xlsum/AyaExpanse-8B.json
346c83e1ddd3eebbd632ec5b692bc3105a9b51c6 9322566 data/submissions_judge_xlsum/CommandA.json
9da56863ddae1bdc3acabf31f109ba72035ceaa4 9322118 data/submissions_judge_xlsum/CommandR7B.json
5ee18e58c9b962c661f8dea8ed34fa7ad0547a8a 9148394 data/submissions_judge_xlsum/DeepSeek-V3.json
71ad2e62166423c11cdcc74140217b39e5e1ca57 9142435 data/submissions_judge_xlsum/GPT-4.1.json
58f27082fd75128509371b9d42ed263c4a9859f7 9147017 data/submissions_judge_xlsum/Llama-3.1-8B.json
2378c6055a40e97663868ecffa3a2c57d20e1ded 9143313 data/submissions_judge_xlsum/Llama-4-Maverick.json
83201711ec55c4c53f45ec9b018f2f1104e111d7 9158268 data/submissions_judge_xlsum/Mistral-7B.json
d2d3c561535c677b524a99fe412493811251b1e4 9144015 data/submissions_judge_xlsum/Mistral-Medium.json
fac6d5f2616a3ee15e86abc079eb514b551c1a9f 9149402 data/submissions_judge_xlsum/Qwen2.5-7B.json
502cec10354f35b51cf99d9333305591ba9f6af0 9148599 data/submissions_judge_xlsum/Qwen3-235B.json
"""
FILES = {path: (sha, int(size)) for sha, size, path in
         (row.split() for row in _FILES.strip().splitlines())}
# The release tree has a Git LFS pointer for this one file
# (blob 053d29f5c5ca245f6e566e064cb73a9dd5bb8e26). Its payload is a blind prompt index.
PROMPTS = "data/mist_25.json"
LFS = f"https://media.githubusercontent.com/media/wmt-conference/wmt25-mist/{REVISION}/"
FILES[PROMPTS] = ("f0774c765d3a6b1aed9fce0992539b5a1ee18639a46ba9ac23fb90552bc9ec86", 27746250)
assert len(FILES) == 32 and sum(n for _, n in FILES.values()) == 393660481


def checked_digest(path: Path, oid: str, size: int) -> str:
    if path.is_symlink() or path.stat().st_size != size:
        raise ValueError(f"wrong file type or size: {path.name}")
    git = hashlib.sha1(f"blob {size}\0".encode())
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            git.update(chunk)
            checksum.update(chunk)
    if (checksum.hexdigest() if len(oid) == 64 else git.hexdigest()) != oid:
        raise ValueError(f"git blob digest mismatch: {path.name}")
    return checksum.hexdigest()


def stage(root: Path, name: str, fetch: bool) -> dict:
    oid, size = FILES[name]
    target = root / name
    if target.exists() or not fetch:
        digest = checked_digest(target, oid, size)
    else:
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        req = urllib.request.Request((LFS if name == PROMPTS else BASE) + name, headers={"User-Agent": "mist25-archive-study/1"})
        for attempt in range(4):
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    tmp = Path(stream.name)
                    try:
                        with urllib.request.urlopen(req, timeout=60) as response:
                            total = 0
                            for chunk in iter(lambda: response.read(1 << 20), b""):
                                total += len(chunk)
                                if total > size:
                                    raise ValueError("release file larger than expected")
                                stream.write(chunk)
                        stream.flush()
                        digest = checked_digest(tmp, oid, size)
                        os.replace(tmp, target)
                    finally:
                        tmp.unlink(missing_ok=True)
                break
            except (OSError, ValueError) as error:
                if attempt == 3:
                    raise RuntimeError(f"failed to fetch and verify {name}") from error
                time.sleep(2 ** attempt)
    return {("lfs_object" if name == PROMPTS else "git_blob"): oid, "bytes": size, "sha256": digest}


def atomic_json(path: Path, obj: dict) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(obj, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


# Numeric content is deliberately discarded. Strings may be checked for type,
# emptiness, task membership and exact ID/content equality, never converted to scores.
def records(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, parse_int=lambda _: 0, parse_float=lambda _: 0.0,
                         parse_constant=lambda _: None)


ALIASES = {"GPT-4": "GPT-4.1", "Gemini-2": "Gemini-2.5-Pro",
           "Llama-3": "Llama-3.1-8B", "Qwen2": "Qwen2.5-7B"}


RUBRICS = {
    "oeg": {"instruction_following": "it", "naturalness": "natural", "coherence": "coherence"},
    "xlsum": {k:k for k in ("faithfulness", "coverage", "coherence", "naturalness")},
}


def judge_key(task: str, dimension: str, item_id: str, system: str) -> str:
    """ID in data/submissions_judge_{task}/{judge}.json for an indexed human cell."""
    rubric = RUBRICS[task][dimension]
    sep = "_#_" if task == "oeg" else "_"
    return sep.join((f"judge_{rubric}", item_id, system))


def tidy(s):
    return " ".join(re.sub(r"<br\s*/?>", " ", s).split())


def verify_oeg(root, prompts, human):
    direct = collections.defaultdict(set)
    for tid, question in prompts.items():
        if tid.startswith("open_ended_generation_"):
            doc, _ = tid[len("open_ended_generation_"):].rsplit("_", 1)
            direct[doc, tidy(question)].add(tid)
    by_item = {}
    exact = set()
    for row in human:
        key = row["doc_id"], row["language"]
        match = direct[key[0], tidy(row["prompt"])]
        assert len(match) == 1, "ambiguous OEG prompt"
        tid = next(iter(match))
        assert by_item.setdefault(key, tid) == tid
        if prompts[tid] == row["prompt"]:
            exact.add(tid)
    assert len(by_item) == len(set(by_item.values())) == 460
    checked = {}
    for short, full in ALIASES.items():
        system_rows = records(root / f"data/submissions/{full}.json")
        generated = {r["taskid"]:r["answer"] for r in system_rows}
        assert len(generated) == len(system_rows)
        seen = set()
        for row in human:
            if row["system"] == short:
                tid = by_item[row["doc_id"], row["language"]]
                assert tidy(generated[tid]) == tidy(row["response"]), f"alias mismatch: {short}"
                seen.add(tid)
        assert len(seen) == 460
        checked[full] = len(seen)
        del system_rows, generated
    diagnostics = {"unique_exact_prompts": len(exact), "unique_normalized_prompts": len(by_item),
                   "alias_verification": checked}
    return by_item, diagnostics


def component_ids(rows, sources):
    """Connect bundles sharing an original review. No text or source hashes leave memory."""
    parent = {x["group"]:x["group"] for x in rows}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    seen = {}
    for row in rows:
        for source in sources[row["item_id"]]:
            if source:
                a, b = root(row["group"]), root(seen.setdefault(source, row["group"]))
                parent[max(a,b)] = min(a,b)
    for row in rows:
        row["component"] = root(row["group"])


def index_humans(root, prompts, task):
    human = records(root / f"data/humeval/{task}.json")
    rows, inputs = [], {}
    info = {}
    if task == "oeg":
        by_item, info = verify_oeg(root, prompts, human)
    by_language = collections.defaultdict(set)
    raters = collections.defaultdict(set)
    item_raters = collections.defaultdict(set)
    cells = collections.defaultdict(set)
    source_stable = collections.defaultdict(set)
    for raw in human:
        lang = raw["language"]
        if task == "oeg":
            group = raw["doc_id"]
            system = raw["system"]
            tid = blind_id = by_item[group, lang]
            rating = raw
            sources = ()
            response = raw["response"]
        else:
            tid = raw["taskid"]
            group, tag, uid = tid.rsplit("_", 2)
            assert lang == tag
            blind_id = group + "_" + uid
            system = raw["model"]
            rating = raw["rating"]
            sources = tuple(sorted(" ".join(unicodedata.normalize("NFKC", z["original"]).casefold().split())
                                   for z in raw["inputs"]))
            response = raw["answer"]
        assert blind_id in prompts
        assert all(type(rating.get(dim)) in (int, float) for dim in RUBRICS[task])
        assert isinstance(response, str)
        assert inputs.setdefault(tid, sources) == sources, "different original sources in menu"
        if sources:
            source_stable[group].add(sources)
        raters[lang].add(rating["rater"])
        item_raters[tid].add(rating["rater"])
        by_language[lang].add(tid)
        assert system not in cells[tid], "repeated generator on human item"
        cells[tid].add(system)
        rows.append({"item_id":tid, "blind_id":blind_id, "language":lang, "group":group, "system":system})
    systems = set.union(*cells.values())
    assert all(v == systems for v in cells.values())
    component_ids(rows, inputs)
    comp = collections.defaultdict(set)
    for row in rows:
        comp[row["component"]].add(row["item_id"])
    info.update({
        "rows":len(rows), "items":len(cells), "systems":sorted(systems),
        "groups":len({x["group"] for x in rows}), "components":len(comp),
        "groups_with_varying_original_sources":sum(len(s)>1 for s in source_stable.values()),
        "largest_component_items":max(map(len,comp.values())),
        "items_per_component_histogram":dict(collections.Counter(map(len,comp.values()))),
        "rater_count_per_item_histogram":dict(collections.Counter(map(len,item_raters.values()))),
        "component_count_per_language":{lang:len({r["component"] for r in rows if r["language"]==lang})
                                        for lang in by_language},
        "items_per_language":{lang:len(ids) for lang,ids in by_language.items()},
        "rater_ids_per_language":{lang:len(ids) for lang,ids in raters.items()},
        "human_dimensions":list(RUBRICS[task])
    })
    return rows, info


def check_judges(root, task, index):
    expected = {judge_key(task, dim, row["item_id"], row["system"]):dim
                for row in index for dim in RUBRICS[task]}
    assert len(expected) == len(RUBRICS[task]) * len(index)
    first, complete, stats = None, set(expected), {}
    for path in sorted(FILES):
        if not path.startswith(f"data/submissions_judge_{task}/"):
            continue
        judge = Path(path).stem
        records_j = records(root / path)
        keys = {r["taskid"] for r in records_j}
        filled = {r["taskid"] for r in records_j if isinstance(r.get("answer"),str) and r["answer"].strip()}
        if first is None:
            first = keys
        missing = expected.keys() - keys
        blank = (expected.keys() & keys) - filled
        duplicates = len(records_j) - len(keys)
        finish = collections.Counter()
        for r in records_j:
            if r["taskid"] in expected:
                value = (r.get("tokens") or {}).get("finish_reason")
                reason = value if value in {"stop", "STOP", "end_turn", "finish", "max_tokens", "length",
                                             "content_filter", "MAX_TOKENS", "SAFETY", "error"} else (
                                                 "absent" if value is None else "other")
                finish[reason] += 1
        if duplicates:
            raise ValueError(f"{judge} has duplicate submission keys")
        stats[judge] = {"rows":len(records_j), "finish_reasons":dict(finish), "same_id_set_as_first":keys==first,
                        "missing_human_keys":len(missing), "extra_keys":len(keys - expected.keys()),
                        "answer_absent_or_blank_on_human_keys":len(blank),
                        "absent_or_blank_by_dimension":dict(collections.Counter(expected[k] for k in blank|missing))}
        complete &= filled
        del keys, filled, records_j
    return {"required_keys":len(expected), "all_judges_have_nonblank_strings":len(complete),
            "files":stats}


def inventory(root):
    blind = records(root / PROMPTS)
    prompts = {r["taskid"]:r["prompt"] for r in blind}
    assert len(prompts) == len(blind) == 19546
    report = {"revision": REVISION, "blind_items":len(blind)}
    index = {}
    for task in RUBRICS:
        index[task], info = index_humans(root, prompts, task)
        info["judge_support"] = check_judges(root, task, index[task])
        report[task] = info
    atomic_json(root / "index.json", index)
    return report


def main() -> None:
    if not __debug__:
        raise RuntimeError("The structural checks require Python assertions.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(".bench/rank2/mist25"))
    cli.add_argument("--fetch", action="store_true", help="download missing files at pinned revision")
    args = cli.parse_args()
    os.umask(0o077)
    args.root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if args.root.stat().st_mode & 0o077:
        raise PermissionError("Use a private staging directory with mode 0700.")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        entries = dict(zip(FILES, pool.map(lambda key: stage(args.root, key, args.fetch), FILES)))
    atomic_json(args.root / "provenance.json", {"revision": REVISION, "files": entries})
    report = inventory(args.root)
    atomic_json(args.root / "structure.json", report)
    print(f"Verified {len(entries)} files. Wrote private inventory to {args.root / 'structure.json'}")


if __name__ == "__main__":
    main()
