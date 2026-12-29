"""Letter labels seen only by the chooser. The students never receive a judgment token."""

from argparse import ArgumentParser
from collections import Counter
import os
import numpy as np
from tiebench import sha256_file, load_json, save_json, hx
from . import chooser as c, chooser_plan as p, chooser_checks as ck

PLAN = "38e1d37e391f7787420b589cf1fd03c32281f5b52146fbe3ffc3e4af5767c65d"
DIR = c.REPORT / "judge_letters"
RAW = c.RUN / "judge_letters"
ARMS = ("AB", "Match", "Other", "BA")


def mixtures(ab, ba):
    assert ab.keys() == ba.keys()
    out = {arm: {} for arm in ARMS}
    counts = Counter()
    for i in ab:
        a, b = ab[i], ba[i]
        assert len(a) == len(b) == 2 and set(a + b) <= {0, 1}
        matched = sum(a) == sum(b)
        group = "same" if a == b else "switch" if matched else "open"
        counts[group] += 1
        if group == "switch":
            assert a == b[::-1] and sorted(a) == [0, 1]
            counts["from_first" if a == [0, 1] else "from_last"] += 1
        for arm, v in zip(
            ARMS, (a, b if matched else a, a if matched else b, b), strict=True
        ):
            out[arm][i] = v
    return out, dict(counts)


def gap(w):
    return sum(a[1] - a[0] for a in w.values()) / len(w)


def source(m, r):
    assert m in c.MAINS and r in p.WRITERS
    assert sha256_file(c.ROOT / "prereg/v4_judge_letters.md") == PLAN
    record = load_json(p.receipt(m, r))
    assert record["source"] == p.origin(m, r)
    return dict(
        plan=PLAN,
        judge=c.LOCK,
        assignment=sha256_file(p.receipt(m, r)),
        code_digest=sha256_file(__file__),
        writer=r,
        chooser=m,
    )


def data(m, r):
    tr, questions, record, original, log = p.data(m, r)
    with np.load(c.files(m)[0], allow_pickle=False) as f:
        choices, *_ = ck.decisions(m, list(original), f["scores"])
    assert choices[:, 0].tolist() == list(original.values())
    pair, counts = mixtures(
        original, dict(zip(original, choices[:, 1].tolist(), strict=True))
    )
    b = {arm: gap(q) for arm, q in pair.items()}
    for name in ("AB", "BA"):
        assert b[name] == log["stats"][name]["b"]
    delta = b["AB"] - b["BA"]
    matched = b["AB"] - b["Match"]
    assert abs(matched - (b["Other"] - b["BA"])) < 1e-12
    assert (
        abs(
            matched
            - 2 * (counts.get("from_first", 0) - counts.get("from_last", 0)) / 1139
        )
        < 1e-12
    )
    specification = dict(
        counts=counts,
        b=b,
        total=delta,
        matched=matched,
        d=int(np.sign(round(delta, 12))),
        e=int(np.sign(round(matched, 12))),
        choices={k: hx(list(v.values())) for k, v in pair.items()},
    )
    return tr, questions, record, pair, specification


def audit(rows, proof, counts):
    assert list(rows) == list(ARMS)
    for field in ("input_digest", "steps", "batch", "n", "ids"):
        assert len({a[field] for a in proof.values()}) == 1
    for a, b in [("AB", "Match"), ("Other", "BA")]:
        assert proof[a]["denom"] == proof[b]["denom"]
        changes = 0
        for j in range(0, len(rows[a]), 2):
            x = rows[a][j : j + 2]
            y = rows[b][j : j + 2]
            assert [r[0] for r in x] == [r[0] for r in y]
            assert sorted(r[1] for r in x) == sorted(r[1] for r in y)
            if x != y:
                assert x[0][1] == y[1][1] and x[1][1] == y[0][1]
                changes += 1
        assert changes == counts.get("switch", 0)
    opened = 0
    for j in range(0, len(rows["AB"]), 2):
        x = {a: [t for q, t, h in rows[a][j : j + 2]] for a in ARMS}
        if sorted(x["AB"]) != sorted(x["BA"]):
            assert x["Match"] == x["AB"] and x["Other"] == x["BA"]
            opened += 1
        else:
            assert x["Match"] == x["BA"] and x["Other"] == x["AB"]
    assert opened == counts.get("open", 0)


def receipt(m, r):
    return DIR / "group" / f"{m}_{r}.json"


def enroll(m, r, verify=False):
    origin = source(m, r)
    tr, ev, config, pair, spec = data(m, r)
    schedule = {}
    copies = {}
    for s in p.SEEDS:
        proof, rows, seen = {}, {}, {}
        for arm in ARMS:
            rows[arm], proof[arm] = p.prepare(tr, pair[arm], s, "paired", "Shared")
            assert proof[arm]["signal"] == spec["b"][arm]
            same = seen.setdefault(proof[arm]["contract"], arm)
            assert rows[arm] == rows[same] and copies.setdefault(arm, same) == same
        assert (
            proof["AB"]
            == load_json(p.receipt(m, r))["training"][f"paired_{s}"]["Shared"]
        )
        audit(rows, proof, spec["counts"])
        schedule[str(s)] = proof
    assert config["test"] == hx(ev)
    info = dict(
        source=origin,
        assignment=spec,
        schedule=schedule,
        copy=copies,
        job=os.environ["SLURM_JOB_ID"],
    )
    path = receipt(m, r)
    if not verify and not path.exists():
        save_json(path, info)
    other = load_json(path)
    other.pop("job")
    assert other == {k: v for k, v in info.items() if k != "job"}
    print(m, r, spec["counts"], spec["b"], spec["d"], spec["e"], copies)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=c.MAINS)
    cli.add_argument("r", choices=p.WRITERS)
    cli.add_argument("--verify", action="store_true")
    enroll(**vars(cli.parse_args()))
