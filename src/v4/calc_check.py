"""Read back every sampled token, recompute exact outcomes and identify training replays."""

import gzip
import json
import os

import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import calc_run as run, calc_probe as c, path_check as grader
from .order_inputs import digest


def original(reader, arm, seed):
    folder, cfg = c.path_run.station(reader, arm, seed)
    audit = c.p.OUT / "checks" / (folder.name + ".json")
    if not audit.is_file():
        return None
    receipt = load_json(audit)
    rec = load_json(folder / "complete.json")
    assert rec["config"] == cfg and receipt["source"] == sha256_file(
        folder / "complete.json"
    )
    assert receipt["measurements"] == sha256_file(folder / "scores.npz") and receipt[
        "program"
    ] == sha256_file(grader.__file__)
    with np.load(folder / "scores.npz", allow_pickle=False) as f:
        values = {k: f[k] for k in f.files}
    assert digest(values) == receipt["digest"]
    return values, receipt, sha256_file(audit)


def trace(z):
    # The generator does not emit unary signs separately. Recompute both parsers.
    f, vals, lit = c.expr.recursive(z[0])
    assert (f, vals, lit) == c.expr.postfix(z[0]) and (f, vals, lit) == (
        z[1].final,
        z[1].steps,
        z[1].literals,
    )
    return tuple(vals + ([f] if vals[-1] != f else []))


def assess(uid, r, rows, samples):
    a = trace(r["correct"])
    b = trace(r["bad"])
    z = trace(r["edited"]) if r["edited"] else None
    k = r["k"]
    m = k is not None
    assert a[-1] == r["gold"] != b[-1]
    if m:
        assert a[:k] == b[:k] and a[k] != b[k] and k + 1 < min(len(a), len(b))
        if z:
            assert z[: k + 1] == b[: k + 1] and z[-1] not in (a[-1], b[-1])
    unit = dict(fixed=m, changed=z is not None)
    for side in (0, 1):

        def get(edit, view="free"):
            i = f"{uid}.{side}.{edit}.{view}"
            u = rows[i]
            ans = grader.parse(u)[0]
            if ans and view != "free":
                ans = (a if view == "right" else b)[: k + 1] + ans
            return ans

        def features(answer, untrue):
            last = answer[-1] if answer else None
            return dict(
                value=last == a[-1],
                error=last == untrue[-1],
                right=answer == a,
                wrong=answer == untrue,
                format=bool(answer),
            )

        def put(label, v):
            name = f"{label}{side}"
            assert name not in unit
            unit[name] = v

        raw = get(0)
        key = f"{uid}.{side}.0.free"
        stochastic = samples[key]
        trials = [features(grader.parse(w)[0], b) for w in stochastic]
        for label, v in features(raw, b).items():
            put("greedy_" + label, v)
            put("draw_" + label, sum(q[label] for q in trials) / len(trials))
        put("draw_ended", sum(q["ended"] for q in stochastic) / len(stochastic))
        put("greedy_ended", rows[key]["ended"])
        if not m:
            continue
        rg, wr = get(0, "right"), get(0, "wrong")
        rs, ws = features(rg, b), features(wr, b)
        for name in rs:
            put("valid_" + name, rs[name])
            put("invalid_" + name, ws[name])
        put("switch", rs["value"] and ws["error"])
        put("switch_trace", rs["right"] and ws["wrong"])
        put("contra", rs["error"] and ws["value"])
        if not z:
            continue
        new = get(1)
        rs2, ws2 = features(get(1, "right"), z), features(get(1, "wrong"), z)
        for name, v in features(new, z).items():
            put("edited_" + name, v)
        raw1, raw2 = features(raw, b), features(new, z)
        for name in ("value", "error", "right", "wrong"):
            put("joint_" + name, raw1[name] and raw2[name])
        put("tracks", ws["error"] and ws2["error"])
        put("retains", rs["value"] and rs2["value"])
        put("all_values", ws["error"] and ws2["error"] and rs["value"] and rs2["value"])
        put("reverse", rs["error"] and rs2["error"] and ws["value"] and ws2["value"])
        put("all_traces", ws["wrong"] and ws2["wrong"] and rs["right"] and rs2["right"])
        for label in ("value", "error", "right", "wrong"):
            put("edited_valid_" + label, rs2[label])
            put("edited_invalid_" + label, ws2[label])
    return unit


def unpack(tok, record, raw, ops, refs):
    samples = {}
    rows = {}
    for r, (key, enc) in zip(raw["rows"], ops, strict=True):
        assert r["id"] == key and key not in rows and r["n_in"] == len(enc)
        assert 1 <= r["n_out"] <= 96 and (r["ended"] or r["n_out"] == 96)
        rows[key] = r
    assert len(raw["sampled"]) == len(refs)
    for key, _ in refs:
        trials = raw["sampled"][key]
        assert key not in samples and len(trials) == record["config"]["samples"] == 8
        samples[key] = []
        for ids in trials:
            assert 1 <= len(ids) <= 96 and tok.eos_token_id not in ids[:-1]
            ended = ids[-1] == tok.eos_token_id
            assert ended or len(ids) == 96
            value = tok.decode(
                ids[:-1] if ended else ids, skip_special_tokens=True
            ).strip()
            samples[key].append(dict(ended=ended, raw=value))
    return rows, samples


def grade(reader, arm, seed, check=False):
    folder, cfg = run.station(reader, arm, seed)
    f = folder / "complete.json"
    rec = load_json(f)
    assert rec["config"] == cfg and rec["job"] != os.environ["SLURM_JOB_ID"]
    assert cfg["temperature"] == 0.7
    name = folder / (rec["job"] + ".json.gz")
    assert sha256_file(name) == rec["measurement"]
    source = load_json(c.BANK)
    tok = c.p.tokenizers([reader])[reader]
    cases = list(c.rows())
    ops, queries, meta = c.encoded(tok, reader, cases)
    assert rec["queries"] == meta and all(
        source["inputs"][reader][k] == v for k, v in meta.items()
    )
    _, contract = c.path_run.training(cfg["original"], None)
    trained = rec["train"]
    assert contract == trained["contract"] and trained["initial"] != trained["final"]
    assert len(trained["losses"]) == 512 and np.isfinite(trained["losses"]).all()
    with gzip.open(name, "rt") as src:
        raw = json.load(src)
    rows, samples = unpack(tok, rec, raw, ops, queries)
    arrays = {}
    details = {}
    for task, old in source["tasks"].items():
        cases_t = [(i, v) for i, v in enumerate(cases) if v["task"] == task]
        assert hx([c.ready(v) for _, v in cases_t]) == old["distinct"]
        keep = [assess(i, v, rows, samples) for i, v in cases_t]
        fields = sorted(set.union(*(set(v) for v in keep)))
        stats = {}
        for key in fields:
            col = np.asarray([r.get(key, 0) for r in keep], float)
            assert len(col) == old["n"] and np.isin(col * 8, np.arange(9)).all()
            arrays[task + "__" + key] = col
            n = sum(key in r for r in keep)
            assert n in (old["n"], old["force"], old["edit"])
            stats[key] = dict(n=int(n), sum=float(col.sum()))
        for panel, kind in [("force", "fixed"), ("edit", "changed")]:
            assert old[panel] == stats[kind]["sum"]
        details[task] = stats
    packed = folder / "scores.npz"
    if not check and not packed.exists():
        np.savez_compressed(packed, **arrays)
    with np.load(packed, allow_pickle=False) as store:
        assert sorted(store.files) == sorted(arrays)
        assert all(np.array_equal(v, store[k]) for k, v in arrays.items())
    doc = dict(
        source=sha256_file(f),
        program=sha256_file(__file__),
        enrollment=sha256_file(c.BANK),
        protocol=c.LOCK,
        job=rec["job"],
        manifest=rec["measurement"],
        reader=reader,
        arm=arm,
        seed=seed,
        early=trained["initial"],
        late=trained["final"],
        measurements=sha256_file(packed),
        digest=digest(arrays),
        details=details,
        entries=len(rows),
        sampled=sum(len(v) for v in samples.values()),
    )
    path = c.OUT / "checks" / (folder.name + ".json")
    if not check and not path.exists():
        save_json(path, doc)
    assert load_json(path) == doc
    print("checked", folder.name, doc["entries"], doc["sampled"])


if __name__ == "__main__":
    grade(**run.args(True))
