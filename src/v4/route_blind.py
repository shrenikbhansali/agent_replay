"""Present proposed calculations without reference answers or solver identities."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from tiebench import load_json, save_json, sha256_file, hx
from . import ROOT, path_values as p, path_pack as pack, path_check as audit

PLAN = "f79326600b9c421a85a20c4db96d52cff9b7588b6f60cfc31aa596c5654492ca"
FOLDER = p.HIDDEN / "blind"
TARGET = p.OUT / "blind"
SIZE = {"train": 48, "gsm": 24, "svamp": 24, "tab": 24}


def rank(kind, s, i):
    return sha256(f"audit-v1/{kind}/{s}/{i}".encode()).hexdigest()


def cases():
    assert sha256_file(ROOT / "prereg/v4_route_audit.md") == PLAN
    train, ref = pack.read("o37", "train")
    active = [row[0] for row in train if row[-1] is not None]
    assert ref["active"] == hx(active) and len(active) == 935
    active = set(active)
    totals = {k: Counter() for k in SIZE}
    sample = []
    for part in ("train", "test"):
        groups = {s: [] for s in p.g.b.PARTS[part]}
        for z, i, q, gold, (s, x), (t, y) in p.g.roster("o37", part):
            keep = i in active if part == "train" else p.conflict(q, gold, x, y)
            if not keep:
                continue
            u, v = x.final == gold, y.final == gold
            assert u + v == 1 + (part == "train")
            c = totals[z]
            c["n"] += 1
            c["both_distinct"] = c.get("both_distinct", 0) + (s != t)
            c["same_operations"] += x.steps == y.steps
            c["equal_length"] += len(p.trace(x)) == len(p.trace(y))
            c["both_multi"] += all(len(w.steps) > 1 for w in [x, y])
            c["answer_any_literal"] += any(
                abs(w.final) in r.literals for w in [x, y] for r in [x, y]
            )
            c["answer_question"] += any(
                w.final in p.g.literal_values(q) for w in [x, y]
            )
            c["answer_reused"] += any(
                w.final in r.steps[:-1] for w in [x, y] for r in [x, y]
            )
            c["answer_substring"] += any(
                p.number(w.final) in q + "\n" + s + "\n" + t for w in [x, y]
            )
            if part == "test":
                h = audit.conditions(q, gold, x, y, s, t)
                c["strict"] += h["both_multi"] and h["no_reuse"] and h["no_substring"]
            c["first_pass"] += u
            c["second_pass"] += v
            flip = bool(int(rank("flip", z, i), 16) % 2)
            groups[z].append(
                (
                    rank("select", z, i),
                    rank("mix", z, i),
                    z,
                    (q, t, s) if flip else (q, s, t),
                    (v, u) if flip else (u, v),
                )
            )
        for z, L in groups.items():
            sample.extend(sorted(L)[: SIZE[z]])
    assert [totals[z]["n"] for z in SIZE] == [935, 247, 181, 496]
    assert len(sample) == sum(SIZE.values()) and len({a[1] for a in sample}) == len(
        sample
    )
    return sorted(sample, key=lambda row: row[1]), {
        z: dict(c) for z, c in totals.items()
    }


def compare(path, data, check=False, mask=False):
    if not check and not path.exists():
        save_json(path, data, privacy_check=not mask)
    assert load_json(path) == data


def main(join=False, check=False):
    rows, totals = cases()
    x = [{"k": k + 1, "data": list(r[3])} for k, r in enumerate(rows)]
    y = [[r[0], r[1], r[2], list(r[4])] for r in rows]
    packet = FOLDER / "sample.json"
    compare(packet, x, check, True)
    meta = dict(
        protocol=PLAN,
        source=sha256_file(__file__),
        keys=hx(y),
        words=sha256_file(packet),
        n=len(x),
    )
    compare(TARGET / "sample.json", meta, check)
    if not join:
        print("ready", len(rows), meta["words"])
        return
    labels = TARGET / "decisions.json"
    ann = load_json(labels)
    assert len(ann) == len(rows)
    out = {z: Counter() for z in SIZE}
    marks = []
    for k, (case, (h, tag, z, _, gold)) in enumerate(zip(ann, rows, strict=True)):
        i, lab, explanation = case
        assert i == k + 1 and len(lab) == 2 and not set(lab) - set("NYU")
        assert len(explanation) > 0 or lab == "YY"
        c = out[z]
        c["n"] += 1
        expected = "".join("Y" if b else "N" for b in gold)
        c["clear_pair"] += expected == lab
        c["uncertain_pair"] += "U" in lab
        c["conflict_pair"] += lab != expected and "U" not in lab
        for a, b in zip(expected, lab):
            c["pass_" + b if a == "Y" else "fail_" + b] += 1
        marks.append([i, tag, z, expected, lab])
    report = dict(
        info=meta,
        judgments=sha256_file(labels),
        census=totals,
        breakdown={z: dict(v) for z, v in out.items()},
        items=marks,
    )
    compare(TARGET / "audit.json", report, check)
    print(report["breakdown"])


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--join", action="store_true")
    a.add_argument("--check", action="store_true")
    main(**vars(a.parse_args()))
