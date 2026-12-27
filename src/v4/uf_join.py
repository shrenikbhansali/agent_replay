"""Join the raw origin of each **test** pair. No learned rewards are loaded.

The worktree-local cache holds no text. It records slots, source model names,
input hashes and comparison groups for reuse by held-out analyses.
"""

from collections import Counter
import gzip
import json
import re
import time
from tiebench import load_json, save_json, sha256_file, hx
from . import ARCHIVE, ROOT, NEW, REPORT
from .hidden_preference import ORAL, DATA, PANELS, load_pairs

FILES = ("evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat")
PLAN = ROOT / "prereg/v4_hidden_source.md"
PRE = "f80a091ca4030f9e4333bd94af291cf1854ebf8c039427f6f7c111ee4334ab22"
AUDIT = ROOT / "results/oral/e12_dataset_audit"
MATCH = NEW / "hidden" / "origin.json"
CARD = REPORT / "hidden" / "source_alignment.json"
MENTION = re.compile(
    r"(?i)\b(?:alpaca|bard|falcon|gpt|chatgpt|openai|llama|mpt|pythia|starchat|ultralm|vicuna|wizardlm)(?:\d+)?\b"
)


def exposure():
    path = AUDIT / "summary.json"
    assert sha256_file(path) == load_json(AUDIT / "checked.json")["summary_sha256"]
    data = load_json(path)["ultrafeedback_h4"]["h4_train_prefs"]
    counts = data["dpo_equal_score_pairs"]["per_model_equal_score_net"]
    assert (
        sum(v["chosen"] for v in counts.values()) == sum(v["rejected"] for v in counts.values()) == 7289
    )
    return {g: (v["chosen"] - v["rejected"]) / (v["chosen"] + v["rejected"]) for g, v in counts.items()}


def exact(record, item, pair, seen, source, related=False):
    """Keep both unique alignment and deterministic first matching slots."""
    prompt = item["prompt"]
    result = dict(
        train_overlap=" ".join(prompt.split()) in seen,
        mentions=any(MENTION.search(text) is not None for text in (prompt, *pair)),
        unique=False,
        found=False,
    )
    if record is None:
        return result
    corpus, completions = record
    options = [[i for i, z in enumerate(completions) if z["response"] == x] for x in pair]
    if not all(options) or pair[0] == pair[1]:
        return result
    i, j = [v[0] for v in options]
    unique = all(len(v) == 1 for v in options)
    if related:
        # The reconstruction uses the *last* top-scoring answer on the right.
        i, j = item["slot_early"], item["slot_late"]
        assert i in options[0] and j in options[1] and i < j
    left, right = completions[i], completions[j]
    score = lambda z: float(z["overall_score"])
    fg = lambda z: float(z.get("fine-grained_score", 0))
    key1, key2 = left["model"], right["model"]
    assert key1 in source and key2 in source
    if related:
        assert key1 == item["model_early"] and key2 == item["model_late"]
        recorded = [item["overall_score"]] * 2
    else:
        recorded = [item["score_c"], item["score_r"]]
    return dict(
        **{k: v for k, v in result.items() if k not in ("unique", "found")},
        found=True,
        unique=unique,
        corpus=corpus,
        slot=[i, j],
        models=[key1, key2],
        discrepancy=[score(left), score(right)] != recorded,
        score_gap=recorded[0] - recorded[1],
        fine_gap=fg(left) - fg(right),
        exposure=source[key1] - source[key2],
    )


def run():
    import pyarrow.parquet as pq

    try:
        from orjson import loads
    except ImportError:
        loads = json.loads
    start = time.monotonic()
    assert sha256_file(PLAN) == PRE
    master = load_json(DATA / "manifest.json")
    train = ORAL / "h4/train_prefs.parquet"
    test = ORAL / "h4/test_prefs.parquet"
    assert sha256_file(train) == master["train_parquet_sha256"]
    assert sha256_file(test) == master["test_parquet_sha256"]
    hist = exposure()
    logs = {}
    seen = set()
    for batch in pq.ParquetFile(train).iter_batches(1024, columns=["prompt"], use_threads=False):
        for p in batch.column(0).to_pylist():
            seen.add(" ".join(p.split()))
    papers = {k: load_pairs(k) for k in PANELS}
    sought = {r["prompt"] for rows, *_ in papers.values() for r in rows}
    files = {}
    index = {}
    total = 0
    for stem in FILES:
        path = ARCHIVE / ".bench/ac1231" / (stem + ".jsonl.gz")
        files[stem] = sha256_file(path)
        with gzip.open(path, "rb") as src:
            for line in src:
                raw = loads(line)
                key = raw["instruction"]
                total += 1
                if key in sought:
                    index[key] = None if key in index else (stem, raw["completions"])
        print(stem, total, len(index), round(time.monotonic() - start, 2), flush=True)
    assert total == 63967
    arrays = {}
    for k, (rows, items, _, _, digest) in papers.items():
        matches = [
            exact(index.get(row["prompt"]), row, text, seen, hist, k == "related")
            for row, text in zip(rows, items, strict=True)
        ]
        ok = [r for r in matches if r["found"]]
        counts = dict(
            total=len(matches),
            aligned=len(ok),
            unique=sum(r["unique"] for r in ok),
            earlier=sum(r["slot"][0] < r["slot"][1] for r in ok),
            unique_earlier=sum(r["unique"] and r["slot"][0] < r["slot"][1] for r in ok),
            training_overlap=sum(r["train_overlap"] for r in matches),
            mentions=sum(r["mentions"] for r in matches),
            discrepancy=sum(r["discrepancy"] for r in ok),
        )
        print(k, counts)
        logs[k] = dict(
            inputs=digest,
            source_digest=hx(matches),
            counts=counts,
            corpora=dict(Counter(z["corpus"] for z in ok)),
        )
        arrays[k] = matches
    rec = dict(
        protocol=PRE,
        files=files,
        summary=logs,
        exposure=hist,
        train=master["train_parquet_sha256"],
        test=master["test_parquet_sha256"],
        audit=sha256_file(AUDIT / "summary.json"),
    )
    rec["alignment"] = save_json(MATCH, arrays, overwrite=True)
    save_json(CARD, rec, overwrite=True)


def read():
    info = load_json(CARD)
    assert info["protocol"] == sha256_file(PLAN) == PRE and info["exposure"] == exposure()
    assert info["alignment"] == sha256_file(MATCH)
    scores = load_json(MATCH)
    for k, v in scores.items():
        assert info["summary"][k]["source_digest"] == hx(v)
        assert info["summary"][k]["inputs"] == load_pairs(k)[-1]
    return scores


if __name__ == "__main__":
    run()
