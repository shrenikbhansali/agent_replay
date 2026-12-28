"""Post-review exchange controls on common conflict opportunities."""

import argparse
import numpy as np
from tiebench import model_path, sha256_file, load_json, save_json
from . import exchange_quality as quality
from . import decode_data as d, decode_exchange as dx, report_decode as report
from .cross_metrics import sampler

LOCK = "d6cce166afe84888377d08217ed194fef061f5ebd54c8ec6a37753ff4b0097d6"


def fields(task, reader, arm, seed, refs, cohort, card, tok):
    p, _, _, ix = cohort
    mode = "python" if task == "apps" else "sql"
    folder, cfg, _, _, _ = dx.cfg_for(mode, reader, arm, seed)
    proof = load_json(dx.results(folder))
    assert sha256_file(dx.results(folder)) == card["inputs"][f"{arm}_{seed}"]
    assert proof["grades_sha"] == sha256_file(folder / "grades.json")
    rec = load_json(folder / "complete.json")
    assert cfg == proof["config"] == rec["config"]
    rows, info = dx.read(cfg, folder, rec, task)
    assert info["stop"] == tok.eos_token_id and info["panel"] == p.hashes
    metric = card["primary"]
    scores = load_json(folder / "grades.json")[task]
    report.project(rows, scores, info, (metric,))
    values = []
    for x, (i, ref, row) in enumerate(zip(ix, refs, rows, strict=True)):
        assert row["id"] == p.rows[i]["id"] and row["j"] == quality.plan.first(*ref)
        grades = {
            k: [int(scores[k + str(a)][x][metric]) for a in (0, 1)] for k in dx.RULES
        }
        tags, events = quality.statistics(ref, row["variants"], grades, info["stop"])
        risk = bool(events["free"]["unequal"])
        pair = "both_copied" in tags and risk
        exchange = events["proposal"]["exact_change"]
        exact = events["proposal"]["exact_reply_swap"]
        later = events["after"]["exact_change"]
        assert not exchange or risk
        assert not pair or sorted(row["variants"]["free"]) == sorted(ref)
        values.append((risk, pair, exchange, exact, later))
    return np.array(values, dtype=bool)


def bootstrap(num, den, cluster):
    """Input is paired seed by question. Histories have already been summed."""
    n, p = num.shape
    assert den.shape == (n, p) and len(cluster) == p
    labels, idx = np.unique(cluster, return_inverse=True)
    m = len(labels)
    rng = np.random.default_rng(143321)
    w = rng.multinomial(m, np.ones(m) / m, size=10000)
    s = rng.multinomial(n, np.ones(n) / n, size=len(w))

    def aggregate(z):
        v = np.stack([np.bincount(idx, weights=y) for y in z], 1)
        return ((w @ v) * s).sum(1)

    a, b = map(aggregate, (num, den))
    ok = b > 0
    values = 100 * a[ok] / b[ok]
    limits = np.percentile(values, [2.5, 97.5]).tolist() if ok.any() else None
    active = den.sum(0) > 0
    unique = int(active.sum())
    groups = len(set(idx[active]))
    precise = n == 3 and unique >= 50 and groups >= 10 and bool(ok.all())
    return dict(
        total=int(den.sum()),
        problems=unique,
        clusters=groups,
        undefined=int((~ok).sum()),
        point=float(100 * num.sum() / den.sum()) if ok.any() else None,
        per_seed=[
            float(100 * t.sum() / w.sum()) if w.any() else None
            for t, w in zip(num, den, strict=True)
        ],
        ci95=limits,
        adequate=precise,
        inside=bool(precise and limits[0] > -5 and limits[1] < 5),
    )


def compare(x, y, cluster):
    """Two balanced batches of histories, by fit, question and outcome."""
    assert x.shape == y.shape and x.ndim == 4
    common = x[..., 1] & y[..., 1]
    den = common.sum(0)
    result = {}
    for k, i in (("exchange", 2), ("verbatim", 3), ("next", 4)):
        a = common & x[..., i]
        b = common & y[..., i]
        result[k] = dict(
            first=int(a.sum()),
            other=int(b.sum()),
            first_only=int((a & ~b).sum()),
            other_only=int((b & ~a).sum()),
            delta=bootstrap(a.sum(0) - b.sum(0), den, cluster),
        )
    return result


def incidence(x, cluster):
    den = x[..., 1]
    unequal = x[..., 0]
    measure = sampler(cluster)
    return dict(
        n=den.size,
        unequal=int(unequal.sum()),
        exact=int(den.sum()),
        distinct=int(den.any(0).sum()),
        risk=measure(unequal.astype(float)),
        frequency=measure(den.astype(float)),
        exchanged=int((x[..., 2] & den).sum()),
        verbatim=int((x[..., 3] & den).sum()),
        next=int((x[..., 4] & den).sum()),
    )


def panel(task, reader, n, control, tok):
    mode = "python" if task == "apps" else "sql"
    cohort = d.t.sample_bank(task)
    bank, _, _, ix = cohort
    cluster = bank.cluster[ix]
    refs = []
    for i in ix:
        texts = [bank.proposals[k][i] for k in d.t.PAIR[mode]]
        refs.append(
            [
                [tok.eos_token_id]
                if mode == "sql" and not s
                else d.t.names.response(tok, mode, s)
                for s in texts
            ]
        )
    columns = {}
    inputs = {}
    for arm in ("oppF", "oppL", control):
        h = "opp" if arm.startswith("opp") else arm
        count = 1 if arm == "base" else n
        path = d.OUT / f"{task}_{reader}_{h}_{count}s.json"
        header = load_json(path)
        assert header["analysis"] == sha256_file(report.__file__)
        assert (
            header["seeds"] == list(d.SEEDS[:count])
            and header["protocol"] == d.PROTOCOL
        )
        assert (
            header["treatment"] == h
            and header["reader"] == reader
            and header["task"] == task
        )
        inputs[h] = sha256_file(path)
        columns[arm] = np.stack(
            [
                fields(task, reader, arm, s, refs, cohort, header, tok)
                for s in d.SEEDS[:count]
            ]
        )
    desc = {k: incidence(v, cluster) for k, v in columns.items()}
    pairs = {}
    for label, arms in (
        ("both", ("oppF", "oppL")),
        ("first", ("oppF",)),
        ("last", ("oppL",)),
    ):
        a = np.stack([columns[k] for k in arms])
        b = np.broadcast_to(columns[control], a.shape)
        pairs[label] = compare(a, b, cluster)
        diff = a[..., 1].astype(float) - b[..., 1]
        pairs[label]["incidence_gap"] = sampler(cluster)(diff.mean(0))
    return dict(inputs=inputs, incidence=desc, matched=pairs)


def run(reader, mode, n, control, check):
    from transformers import AutoTokenizer

    assert sha256_file(d.ROOT / "prereg/v4_redirection.md") == LOCK
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    tasks = ("apps",) if mode == "python" else ("bird", "spider")
    for t in tasks:
        out = dict(
            task=t,
            reader=reader,
            control=control,
            n=n,
            protocol=LOCK,
            implementation=sha256_file(__file__),
            grouping=sha256_file(quality.__file__),
            **panel(t, reader, n, control, tok),
        )
        path = d.OUT / "specificity" / f"{t}_{reader}_{control}_{n}s.json"
        if not check and not path.exists():
            save_json(path, out)
        assert load_json(path) == out
        print(t, reader, n, control, out["matched"]["both"]["exchange"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("mode", choices=("sql", "python"))
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("control", choices=("sym", "base"))
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
