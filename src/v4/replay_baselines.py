"""Order and answer-class controls on immutable proposal banks, without grading anew."""

from collections import Counter, defaultdict
from pathlib import Path
import os
import sys
import numpy as np
from tiebench import hx, sha256_file
from . import ROOT, replay_panel as p, replay_stats as s, math_data as math
from .award_data import read, store
from .award_bank import clean

LOCK = ROOT / "prereg/v4_teacher_baselines.md"
NAMES = ("first", "complete", "plurality", "shortest_in_plurality")


def select(domain, uid, texts, caps, order):
    """Return indices in the original list. No labels or reference values."""
    assert len(order) == len(set(order)) == 4
    keys = {}
    for j in order:
        if caps[j] or not texts[j]:
            continue
        a = math.numeric(math.boxed(texts[j])) if domain == "math" else texts[j]
        if a is not None:
            keys[j] = a
    first = order[0]
    out = dict(first=first, complete=next(iter(keys), first))
    if keys:
        freq = Counter(keys.values())
        top = min(freq, key=lambda a: (-freq[a], hx([uid, a])))
        pool = [i for i, a in keys.items() if a == top]
    else:
        pool = order
    out["plurality"] = pool[0]
    out["shortest_in_plurality"] = min(
        pool, key=lambda j: (len(texts[j]), hx(texts[j]))
    )
    return out


def intervals(records):
    if not records:
        return None
    grouped = defaultdict(list)
    names = list(records[0][1])
    for uid, row in records:
        assert list(row) == names
        grouped[uid].append([1] + [int(row[k]) for k in names])
    totals = np.array([np.sum(v, axis=0) for v in grouped.values()])
    rng = np.random.default_rng(261607)
    A = np.concatenate(
        [
            totals[rng.integers(len(totals), size=(200, len(totals)))].sum(1)
            for _ in range(50)
        ]
    )
    avg = A[:, 1:] / A[:, :1]
    limits = np.quantile(avg, [0.025, 0.975], axis=0)
    values = totals.sum(0)
    return dict(
        n=len(records),
        groups=len(totals),
        metrics={
            k: dict(
                count=int(values[j + 1]),
                mean=float(values[j + 1] / values[0]),
                ci95=limits[:, j].tolist(),
            )
            for j, k in enumerate(names)
        },
    )


def teacher(domain):
    root = s.teacher.HOME
    meta = read(s.paths(domain)[1])
    file = root / f"checks-{domain}.json"
    assert meta["grades"] == sha256_file(file)
    assert meta["config"] == s.teacher.config()
    assert meta["inputs"] == [sha256_file(s.teacher.path(domain, j)) for j in range(4)]
    grades = read(file)["grades"]
    rows = [r for j in range(4) for r in s.teacher.joined(domain, j)]
    assert len(rows) * 4 == len(grades)
    entries, all_pass = [], []
    for i, r in enumerate(rows):
        uid = r["id"]
        texts = [
            v["text"].strip() if domain == "math" else clean(v["text"])
            for v in r["options"]
        ]
        caps = [v["stop"] is None for v in r["options"]]
        x, y = [
            select(domain, uid, texts, caps, a) for a in ([0, 1, 2, 3], [3, 2, 1, 0])
        ]
        x["teacher"] = int(np.argmax(r["forward"]))
        y["teacher"] = 3 - int(np.argmax(r["reverse"]))
        ok = grades[4 * i : 4 * i + 4]
        row = {}
        assert texts[x[NAMES[-1]]] == texts[y[NAMES[-1]]]
        for direction, picks in [("f", x), ("r", y)]:
            t = picks["teacher"]
            for name, j in picks.items():
                row[name + "_" + direction] = int(ok[j])
                row[name + "_vs_teacher_" + direction] = int(ok[j]) - int(ok[t])
                row[name + "_matches_teacher_" + direction] = texts[j] == texts[t]
            row["plurality_disagreement_" + direction] = (
                ok[picks[NAMES[-1]]] != ok[picks[NAMES[-2]]]
            )
        for name in x:
            a, b = x[name], y[name]
            row[name + "_gap"] = int(ok[b]) - int(ok[a])
            row[name + "_exchange"] = ok[a] and ok[b] and texts[a] != texts[b]
        entries.append((uid, row))
        if all(ok):
            all_pass.append((uid, row))
    report = intervals(entries)
    c = meta["all_lists"]["counts"]
    for name, orig in [
        ("teacher_f", "forward_pass"),
        ("teacher_r", "reverse_pass"),
        ("teacher_exchange", "exchange"),
    ]:
        assert report["metrics"][name]["count"] == c[orig]
    return dict(all=report, all_pass=intervals(all_pass))


def deployment(domain):
    counts = {a: Counter() for a in ("original", "front", "back")}
    for r in p.verify(domain):
        ids = p.displays(dict(candidates=list(range(6)), id=r["id"]))
        assert [[r["candidates"][i] for i in order] for order in ids] == p.displays(r)
        answers = []
        for name, order in zip(counts, ids, strict=True):
            picks = select(domain, r["id"], r["candidates"], r["caps"], order)
            good = r["grades"]
            counts[name]["ceiling"] += int(any(good[i] for i in order))
            for k, i in picks.items():
                counts[name][k] += int(good[i])
            a, b = [picks[k] for k in NAMES[-2:]]
            counts[name]["class_disagreements"] += int(good[a] != good[b])
            counts[name]["witness_changes"] += int(
                r["candidates"][a] != r["candidates"][b]
            )
            answers.append(r["candidates"][b])
        assert answers[1] == answers[2]
    o, f, b = counts.values()
    panel = read(p.HOME / f"panel-{domain}.json")["opportunity"]
    assert (
        o["ceiling"] == panel["any_original"]
        and f["ceiling"] == b["ceiling"] == panel["any_upgraded"]
    )
    effects = {}
    for k in NAMES:
        mean = (f[k] + b[k]) / (2 * p.N)
        effects[k] = dict(mean=mean, gain=mean - o[k] / p.N, gap=(f[k] - b[k]) / p.N)
    return dict(
        n=p.N,
        counts=counts,
        upgraded=effects,
        retrospective_headroom=f["ceiling"] / p.N
        - max(x["mean"] for x in effects.values()),
    )


def main(domain):
    assert domain in p.DOMAINS and os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    os.umask(0o077)
    # Exact ties in the answer class. Changing only the witness may change its text.
    x = [r"long \boxed{1}", r"\boxed{1.0}", r"\boxed{0}", r"\boxed{2}"]
    a, b = [
        select("math", "x", x, [False] * 4, o) for o in ([0, 1, 2, 3], [3, 2, 1, 0])
    ]
    assert a["plurality"] == 0 and b["plurality"] == 1
    assert a[NAMES[-1]] == b[NAMES[-1]] == 1
    assert select("code", "x", x, [True] * 4, [3, 2, 1, 0])["complete"] == 3
    out = dict(
        domain=domain,
        job=os.environ["SLURM_JOB_ID"],
        train=teacher(domain),
        dev=deployment(domain),
        source=dict(
            script=sha256_file(Path(__file__)),
            design=sha256_file(LOCK),
            math=sha256_file(math.__file__),
            teacher=sha256_file(s.paths(domain)[1]),
            panel=sha256_file(p.HOME / f"panel-{domain}.json"),
        ),
    )
    store(p.HOME / f"cheap-{domain}.json", out)
    print(domain, out["dev"])


if __name__ == "__main__":
    main(sys.argv[1])
