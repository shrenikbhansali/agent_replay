"""Second archive reader for the identity study. Every input path is gated.

Only the already-frozen enrollment, provenance and score caches are inputs.
Neither a fitted ranking nor an assessment aggregate is used to construct a row.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".bench/rank2"
EVIDENCE = ROOT / "rank2/evidence"
SIZES = {"w26": 4, "mist": 24, "rbench": 2}


def require_locks():
    if not __debug__:
        raise RuntimeError("Run without -O. The lock and integrity checks require assertions.")
    from rank2.identity_data import require_locks as registered_guard
    registered_guard()


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def file_digest(f):
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def load(f):
    with f.open(encoding="utf-8") as stream:
        return json.load(stream)


def norm(txt):
    return " ".join(unicodedata.normalize("NFKC", txt).casefold().split())


class Links:
    """Map each document to the minimum document ID in its connected component."""
    def __init__(self):
        self.documents = defaultdict(set)

    def connect(self, doc, key):
        self.documents[key].add(doc)

    def components(self):
        graph = defaultdict(set)
        for docs in self.documents.values():
            center = min(docs)
            graph[center].update(docs)
            for k in docs:
                graph[k].add(center)
        labels = {}
        for start in sorted(graph):
            if start in labels:
                continue
            todo = [start]
            while todo:
                node = todo.pop()
                if node not in labels:
                    labels[node] = start
                    todo.extend(graph[node])
        return labels


@dataclass
class Panel:
    name: str
    systems: list
    judges: list
    item: np.ndarray
    group: np.ndarray
    history: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def check(self):
        assert self.systems == sorted(set(self.systems))
        assert self.judges == sorted(set(self.judges))
        n, t, j = self.x.shape
        assert self.y.shape == (n, t) and self.item.shape == self.group.shape == self.history.shape == (n,)
        assert self.history.dtype == np.bool_ and len(set(self.item)) == n
        assert (t, j) == (len(self.systems), len(self.judges))
        assert np.isfinite(self.x).all() and np.isfinite(self.y).all()
        assert 0 <= self.y.min() <= self.y.max() <= 1
        g = [set(self.group[m]) for m in (self.history, ~self.history)]
        assert min(map(len, g)) >= 2 and g[0].isdisjoint(g[1])


def half(groups, salt):
    return np.array([int(digest(salt + d), 16) < 2**255 for d in groups])


def wmt():
    require_locks()
    import pyarrow.parquet as pq
    root = DATA / "wmt26"
    release = load(EVIDENCE / "w26_stage.json")
    design = load(EVIDENCE / "w26_enroll.json")["design"]
    assert release["pin"] == design["pin"] == "99e33155f88540c0c2855b810e42d5f3eab63fe7"
    assert design["salt"] == "acl-ranking-wmt26-0" and len(release["panels"]) == 21
    for filename, (_, checksum) in release["source"].items():
        assert file_digest(root / filename) == checksum
    mt = {r["system"] for r in pq.read_table(root / "mt_systems.parquet").to_pylist()
          if r["system_type"] == "mt"}
    metadata = {r["run_id"]: r for r in pq.read_table(root / "systems.parquet").to_pylist()
                if "task2" in r["tasks"] and r["uses_reference"] is False}
    judges = sorted(set(metadata).intersection(*(set(v["judges"]) for v in release["panels"].values())))
    assert judges == design["roster"] and len(judges) == 17
    core = {"eng_Latn~arz_Arab", "eng_Latn~ind_Latn", "eng_Latn~tha_Thai", "zho_Hans~jpn_Jpan"}
    assert core == set(design["core"])
    archive = pq.ParquetFile(root / "wmt26-grand.parquet")
    columns = []
    for j in judges:
        if not metadata[j]["is_baseline"]:
            field = "submission__task2__" + j + "__predictions"
        elif j.isdecimal():
            field = "baseline__task2__" + j + "__predictions"
        else:
            field = f"baseline__task1_deduplicated__{j}_task1__deduplicated__predictions"
            if field not in archive.schema_arrow.names:
                field = f"baseline__task1__{j}_task1__predictions"
        assert field == release["models"][j]["column"]
        columns.append(field)
    assert len(set(columns)) == 17
    rows = defaultdict(list)
    links = Links()
    # Component construction also involves complete items outside the primary
    # directions. Decode only presence in those human records, no judge readout.
    for b in archive.iter_batches(batch_size=128, use_threads=False,
                                  columns=["item_id", "src", "hyps", "ground_truth__record"] + columns):
        cols = {key: b.column(i) for i, key in enumerate(b.schema.names)}
        for i, key in enumerate(cols["item_id"].to_pylist()):
            source, lang, tgt, domain, document, _ = key.split("_###_")
            if source != "official":
                continue
            lp = lang + "~" + tgt
            raw = cols["ground_truth__record"][i].as_py()
            truth = json.loads(raw or "[]", parse_float=str, parse_int=str, parse_constant=str)
            if not truth:
                assert lp not in core
                continue
            assert len(truth) == 1 and truth[0].get("item_id", key) == key
            systems = design["panels"][lp]["systems"]
            assert sorted(mt & set(json.loads(cols["hyps"][i].as_py()))) == systems
            seen = defaultdict(list)
            for screen in truth[0]["screens"]:
                for name, v in screen["task2_pred"].items():
                    if name in mt and str(v).lower() not in {"none", "null", "nan", ""}:
                        seen[name].append(v)
            if any(s not in seen for s in systems):
                assert lp not in core
                continue
            doc = digest("|".join(("wmt26", lang, domain, document)))
            links.connect(doc, norm(cols["src"][i].as_py()))
            if lp not in core:
                continue
            yy = []
            for s in systems:
                rv = list(map(float, seen[s]))
                assert all(0 <= v <= 100 for v in rv)
                y = math.fsum(rv) / len(rv) / 100.0
                mean = np.mean(rv) / 100.0
                assert abs(y - mean) < 1e-15
                yy.append(mean)
            xx = np.empty((len(systems), len(judges)))
            for j, field in enumerate(columns):
                pred, = json.loads(cols[field][i].as_py())
                assert pred.get("item_id", key) == key
                xx[:, j] = [float(pred["task2_pred"][s]) for s in systems]
            rows[lp].append((digest(key), doc, xx, yy))
    comps = links.components()
    assert len(set(comps.values())) == design["components"]
    for lp in sorted(core):
        items, docs, x, y = zip(*rows[lp])
        groups = [comps[d] for d in docs]
        assert len(items) == design["panels"][lp]["n"]
        yield Panel("w26/" + lp, design["panels"][lp]["systems"], judges,
                    np.array(items), np.array(["w26:" + g for g in groups]),
                    half(groups, design["salt"]), np.asarray(x), np.asarray(y))


def mist():
    require_locks()
    base = DATA / "mist25"
    release = load(EVIDENCE / "mist_enroll.json")
    assert release["header"]["revision"] == "5d5426360140e41de33ca9f1ffff6368c73a9a11"
    for name, want in release["files"].items():
        assert file_digest(base / name) == want
    judges = ["CommandR7B", "DeepSeek-V3", "GPT-4.1", "Mistral-Medium", "Qwen2.5-7B"]
    assert judges == release["complete"]
    root = base / "data"
    tidy = lambda s: " ".join(re.sub(r"<br\s*/?>", " ", s).split())
    lookup = defaultdict(set)
    for q in load(root / "mist_25.json"):
        tid = q["taskid"]
        if tid.startswith("open_ended_generation_"):
            doc = tid.removeprefix("open_ended_generation_").rsplit("_", 1)[0]
            lookup[doc, tidy(q["prompt"])].add(tid)
    aliases = {"GPT-4": "GPT-4.1", "Qwen2": "Qwen2.5-7B", "Gemini-2": "Gemini-2.5-Pro",
               "Llama-3": "Llama-3.1-8B"}
    # Independently confirm the four shortened OEG aliases using the actual
    # submitted response for each prompt, without relying on the cached index.
    for short, full in aliases.items():
        by_id = {z["taskid"]: z["answer"] for z in load(root / "submissions" / (full + ".json"))}
        seen = set()
        for d in load(root / "humeval/oeg.json"):
            if d["system"] != short:
                continue
            item, = lookup[d["doc_id"], tidy(d["prompt"])]
            assert tidy(d["response"]) == tidy(by_id[item])
            seen.add(item)
        assert len(seen) == 460
        del by_id
    for task in ("oeg", "xlsum"):
        responses = defaultdict(dict)
        langs, docs, raters = {}, {}, {}
        links = Links()
        oeg = task == "oeg"
        for row in load(root / "humeval" / f"{task}.json"):
            if oeg:
                doc = row["doc_id"]
                item, = lookup[doc, tidy(row["prompt"])]
                system = row["system"]
                name = aliases.get(system, system)
                answer = "judge_it_#_" + item + "_#_" + system
                rating = row
                links.connect(doc, doc)
            else:
                item = row["taskid"]
                doc, lang, _ = item.rsplit("_", 2)
                assert lang == row["language"]
                name = row["model"]
                answer = f"judge_faithfulness_{item}_{name}"
                rating = row["rating"]
                links.connect(doc, ("bundle", doc))
                for review in row["inputs"]:
                    if line := norm(review["original"]):
                        links.connect(doc, ("review", line))
            assert langs.setdefault(item, row["language"]) == row["language"]
            assert docs.setdefault(item, doc) == doc
            assert raters.setdefault(item, rating["rater"]) == rating["rater"]
            raw = rating["instruction_following" if oeg else "faithfulness"]
            assert type(raw) in (int, float) and 1 <= raw <= 7
            assert name not in responses[item]
            responses[item][name] = (answer, (raw - 1) / 6)
        sys = sorted(set().union(*(set(v) for v in responses.values())))
        assert len(sys) == (16 if oeg else 17)
        assert all(len(slots) == len(sys) for slots in responses.values())
        labels = {k for details in responses.values() for k, _ in details.values()}
        assert len(labels) == len(responses) * len(sys)
        numbers = {k: [] for k in labels}
        for j in judges:
            visited = set()
            for r in load(root / f"submissions_judge_{task}" / f"{j}.json"):
                key = r["taskid"]
                if key not in labels:
                    continue
                stripped = r["answer"].strip()
                assert key not in visited and r["tokens"]["finish_reason"] == "stop"
                assert len(stripped) == 1 and stripped in "1234567"
                numbers[key].append(ord(stripped) - 48)
                visited.add(key)
            assert visited == labels
        groups = links.components()
        units = set(groups.values())
        plan = release["panels"][task]["split"]
        assert len(units) == plan["n"] == (46 if oeg else 163)
        # Recreate selection from the frozen salt, independently of the staged row index.
        order = sorted(units, key=lambda g: digest(plan["salt"] + " " + g))
        sel = set(order[:len(units) // 2])
        assert digest(json.dumps(sorted(sel))) == plan["commit"]
        for lang in sorted(set(langs.values())):
            keys = sorted(k for k in responses if langs[k] == lang)
            items = [[responses[k][s] for s in sys] for k in keys]
            y = np.array([[v for _, v in slots] for slots in items])
            x = np.array([[numbers[a] for a, _ in slots] for slots in items], dtype=float)
            g = [groups[docs[k]] for k in keys]
            train = np.array([u in sel for u in g])
            assert train.sum() == plan["select"][lang]
            yield Panel(f"mist/{task}/{lang}", sys, judges, np.array(list(map(digest, keys))),
                        np.array([f"mist:{task}:" + digest(d) for d in g]), train, x, y)


def reward_matrix(task, tag, report, shape, aliases):
    """Gather frozen float32 outputs by original ID, never assume file order."""
    require_locks()
    enc = DATA / "routes/encoded" / tag
    score = DATA / "routes/scored" / tag / task
    plan = report["plan"]
    assert report == load(score / "complete.json") and plan == load(score / "plan.json")
    assert (plan["suite"], plan["tag"]) == (task, tag)
    assert plan["inputs"]["source"] == file_digest(EVIDENCE / "rbench_bank.json")
    assert plan["inputs"]["tag"] == tag
    assert plan["inputs"]["lock"] == file_digest(EVIDENCE / f"{tag}_lock.json")
    encoded = enc / (task + ".npz")
    metadata = load(enc / (task + ".json"))
    assert metadata["meta"] == plan["inputs"]
    assert metadata["file"] == plan["source"] == file_digest(encoded)
    with np.load(encoded, allow_pickle=False) as a:
        take, ends, lengths = a["ref"], a["offset"], a["raw"]
    for k, arr in (("ref", take), ("offset", ends), ("raw", lengths)):
        assert digest(arr.tobytes()) == metadata["tokens"]["sig"][k]
    assert take.shape == lengths.shape == shape
    size = len(ends) - 1
    assert ends[0] == 0 and ends[-1] == plan["tokens"] and size == plan["distinct"]
    assert np.array_equal(np.unique(take), np.arange(size))
    assert np.array_equal(np.diff(ends)[take], np.minimum(lengths, 8192))
    for a, b in aliases:
        assert take.flat[a] == take.flat[b]
    parts = sorted(score.glob("block*.npz"))
    assert len(parts) == plan["shards"]
    assert digest(json.dumps(list(map(file_digest, parts)))) == report["shas"]
    key = digest(json.dumps(plan, sort_keys=True))
    original, values = [], []
    for i, path in enumerate(parts):
        assert path.name == f"block{i * plan['block']:06d}.npz"
        with np.load(path, allow_pickle=False) as shard:
            ids, reward = shard["ids"], shard["values"]
            assert ids.ndim == 1 and ids.shape == reward.shape and reward.dtype == np.float32
            assert digest(reward.tobytes()) == shard["sig"].item() and shard["key"].item() == key
            original.append(ids)
            values.append(reward)
    original = np.concatenate(original)
    # The input scheduler sorts by descending length and uses stable ties.
    assert np.array_equal(original, np.argsort(-np.diff(ends), kind="stable"))
    out = np.concatenate(values)[np.argsort(original)]
    assert digest(out.tobytes()) == report["produced"]
    return out[take].astype(float)


def rbench():
    require_locks()
    bank = load(EVIDENCE / "rbench_bank.json")
    manifest = load(EVIDENCE / "rbench_stage.json")
    enroll = load(EVIDENCE / "rbench_enroll.json")
    stored = load(EVIDENCE / "rbench_primary.json")
    assert manifest["source"] == "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"
    assert bank["source"] == file_digest(EVIDENCE / "rbench_stage.json")
    assert enroll["meta"]["salt"] == "acl-ranking-llmrouterbench-0"
    judges = ["l1", "q17", "q4", "tulu"]
    for task, count in [("livecodebench", 37), ("mmlupro", 35)]:
        roster = bank["suites"][task]
        folder = DATA / bank["job"]
        answers, index = [folder / (task + ext) for ext in (".jsonl", ".ids")]
        assert file_digest(index) == roster["mapping"] and file_digest(answers) == roster["sha"]
        design = load(index)
        rows, keys, flags = (design[k] for k in ("used", "groups", "formatted"))
        assert rows == sorted(set(rows)) and len(rows) == len(keys) == roster["rows"]
        assert digest(json.dumps([rows, keys, flags])) == roster["identity"]
        source = {info["model"]: path for path, info in manifest["files"].items()
                  if info["suite"] == task and info["model"] != "openrouter"
                  and info["split"] == ("test_1000" if task == "mmlupro" else "test")}
        systems = sorted(source)
        assert systems == roster["systems"] and len(systems) == count
        with answers.open() as stream:
            dialogs = [json.loads(line) for line in stream]
        assert len(dialogs) == len(rows)
        y = np.empty((len(rows), count))
        seen, duplicates = {}, []
        original = {}
        order = None
        for j, name in enumerate(systems):
            filename = source[name]
            path = DATA / manifest["job"] / filename
            assert file_digest(path) == manifest["files"][filename]["sha"]
            with path.open() as stream:
                data = json.load(stream, parse_int=str, parse_float=str, parse_constant=str)["records"]
            ids = [r["index"] for r in data]
            assert len(ids) == len(set(ids)) == roster["records"]
            if order is None:
                order = ids
            assert order == ids
            for i, ix in enumerate(rows):
                record = data[ix]
                prompt, outputs = dialogs[i]
                assert record["prompt"] == prompt and len(outputs) == count
                assert digest(norm(record["origin_query"])) == keys[i]
                assert original.setdefault(i, record["origin_query"]) == record["origin_query"]
                if task == "livecodebench":
                    raw = record.get("prediction") or ""
                    expected = chr(96)*3 + "python\n" + raw + "\n" + chr(96)*3
                else:
                    raw = (record.get("raw_output") or "").split("</think>")[-1].strip()
                    expected = raw
                assert bool(raw) == flags[i][j] and expected == outputs[j]
                pos = i * count + j
                prev = seen.setdefault((prompt, expected), pos)
                if prev != pos:
                    duplicates.append((prev, pos))
                val = float(record["score"])
                assert val in (0.0, 1.0)
                y[i, j] = val
            del data
        del seen, dialogs, original
        x = np.dstack([reward_matrix(task, tag, stored["evidence"][task]["records"][tag],
                                     y.shape, duplicates) for tag in judges])
        train = half(keys, enroll["meta"]["salt"])
        for side, sel in (("select", train), ("assess", ~train)):
            ref = enroll["panels"][task][side]
            pairs = [(i, u) for i, u, use in zip(rows, keys, sel) if use]
            assert ref["n"] == len(pairs) and digest(repr(pairs)) == ref["id"]
        yield Panel("rbench/" + task, systems, judges,
                    np.array([digest(f"{task}/{i}") for i in rows]),
                    np.array(["rbench:" + g for g in keys]), train, x, y)


def panels():
    require_locks()
    training, test = set(), set()
    for source, read in (("w26", wmt), ("mist", mist), ("rbench", rbench)):
        seen = set()
        for panel in read():
            assert panel.name.startswith(source + "/") and panel.name not in seen
            panel.check()
            training.update(panel.group[panel.history])
            test.update(panel.group[~panel.history])
            seen.add(panel.name)
            yield panel
        assert len(seen) == SIZES[source]
    assert training.isdisjoint(test)
