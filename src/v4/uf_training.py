"""Map E1.5 training ties to original UltraFeedback generators, without model scores."""

from collections import Counter
import gzip
import hashlib
from tiebench import sha256_file, load_json, save_json, hx
from . import ARCHIVE, NEW, ORAL, REPORT
from . import uf_join as u
from . import hidden_preference as h

TRAIN = ORAL / "h4/train_prefs.parquet"
CARD = REPORT / "hidden/training_sources.json"
CACHE = NEW / "hidden/train_sources.json"


def rows():
    import pyarrow.parquet as pq

    cols = ["prompt", "prompt_id", "chosen", "rejected", "score_chosen", "score_rejected"]
    k = 0
    for batch in pq.ParquetFile(TRAIN).iter_batches(1024, columns=cols, use_threads=False):
        raw = [column.to_pylist() for column in batch.columns]
        for q, prompt_id, chosen, rejected, left, right in zip(*raw, strict=True):
            assert float(left) >= float(right)
            assert q == chosen[0]["content"] == rejected[0]["content"]
            a, b = chosen[1]["content"], rejected[1]["content"]
            assert chosen[1]["role"] == rejected[1]["role"] == "assistant"
            tie = abs(float(left) - float(right)) < 1e-9
            if not tie or a.strip() != b.strip():
                yield k, str(prompt_id), q, a, b, float(left), float(right), tie
            k += 1


def ordered_key(pid, a, b, tie):
    if tie:
        a, b = sorted([a.strip(), b.strip()])
    sep = lambda x: hashlib.md5(x.encode()).hexdigest()
    return pid + "|" + sep(a) + "|" + sep(b)


def link():
    from orjson import loads

    m = load_json(h.DATA / "manifest.json")
    assert sha256_file(h.SOURCE / "summary.json") == h.E15
    assert m == load_json(h.SOURCE / "summary.json")["data_manifest"]
    raw = load_json(u.CARD)
    assert sha256_file(TRAIN) == raw["train"] == m["train_parquet_sha256"]
    source = u.exposure()
    tie_data = {}
    digests = [hashlib.sha256(), hashlib.sha256()]
    n = 0
    seen = Counter()
    for i, pid, q, a, b, c, r, tie in rows():
        k = ordered_key(pid, a, b, tie)
        digests[int(tie)].update((k + "\n").encode())
        n += 1
        seen[" ".join(q.split())] += 1
        if tie:
            tie_data[i] = (dict(prompt=q, score_c=c, score_r=r), (a, b))
    assert digests[0].hexdigest() == m["strict_pairs_digest"]
    assert digests[1].hexdigest() == m["tie_unordered_multiset_digest"]
    assert n == m["n_train_total_kept"] and len(tie_data) == m["n_train_distinct_ties"]
    wanted = {rec["prompt"] for rec, _ in tie_data.values()}
    entries = {}
    for stem in u.FILES:
        p = ARCHIVE / ".bench/ac1231" / (stem + ".jsonl.gz")
        assert raw["files"][stem] == sha256_file(p)
        with gzip.open(p, "rb") as f:
            for line in f:
                z = loads(line)
                if z["instruction"] in wanted:
                    q = z["instruction"]
                    entries[q] = None if q in entries else (stem, z["completions"])
        print(stem, len(entries), flush=True)
    record = {}
    for i, (sample, pair) in tie_data.items():
        q = sample["prompt"]
        match = u.exact(entries.get(q), sample, pair, set(), source)
        del match["train_overlap"]
        match["distinct"] = " ".join(pair[0].split()) != " ".join(pair[1].split())
        match["repeats"] = seen[" ".join(q.split())]
        record[str(i)] = match
    ok = [r for r in record.values() if r["unique"] and not r["discrepancy"] and r["distinct"]]
    assert all(a != b for a, b in (r["models"] for r in ok))
    eligible = [z for z in record.values() if z["distinct"] and z["found"]]

    def earlier(items):
        return sum(z["slot"][0] < z["slot"][1] for z in items)

    info = dict(
        kept=n,
        ties=len(record),
        distinct=sum(z["distinct"] for z in record.values()),
        aligned=len(eligible),
        unique=sum(z["unique"] for z in record.values()),
        distinct_earlier=earlier(eligible),
        unique_exact_distinct=len(ok),
        unique_earlier=earlier(ok),
        name=sum(z["mentions"] for z in ok),
        repeated=sum(z["repeats"] > 1 for z in ok),
        chosen=dict(Counter(z["models"][0] for z in ok)),
        rejected=dict(Counter(z["models"][1] for z in ok)),
        pair_counts=dict(Counter("/".join(sorted(z["models"])) for z in ok)),
        inputs=sha256_file(u.CARD),
        source=sha256_file(__file__),
        signature=hx(record),
        exact=raw["train"],
    )
    assert info["aligned"] == 7289 and info["distinct_earlier"] == 7280
    print({k: v for k, v in info.items() if type(v) == int}, flush=True)
    if CARD.exists():
        assert load_json(CARD) == info
    save_json(CACHE, record, overwrite=True)
    if not CARD.exists():
        print("frozen", save_json(CARD, info))


def read():
    info = load_json(CARD)
    assert info["inputs"] == sha256_file(u.CARD) and info["source"] == sha256_file(__file__)
    data = load_json(CACHE)
    assert hx(data) == info["signature"]
    return {int(i): z for i, z in data.items()}


if __name__ == "__main__":
    link()
