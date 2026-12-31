"""Prospective mixed-bank acquisitions. Isolate the Gemma overlay in its own job."""

import os
import sys
import time
from tiebench import hx, sha256_file
from . import ROOT, REPORT
from .award_data import WORK, OUT, read, store, load

HOME = OUT / "mixed"
LOCK = ROOT / "prereg/v4_award_mixed.md"
SOURCE = ("gr8", "phi14", "gemma412")
N = 384
SHARDS = 4


def context():
    files = [
        "award_data",
        "award_transfer",
        "award_collect",
        "award_bank",
        "recognition_infer",
        "math_generate",
        "gemma",
        "recognition_code",
    ]
    return dict(
        plan=sha256_file(LOCK),
        sources={f: sha256_file(ROOT / f"src/v4/{f}.py") for f in files},
        models={k: sha256_file(ROOT / f"env/{k}.json") for k in (*SOURCE, "ms24")},
        data={d: sha256_file(WORK / f"{d}.json") for d in ("math", "taco")},
    )


def taco(keys=False):
    receipt = read(WORK / "taco.json")
    assert receipt["plan"] == sha256_file(LOCK) and receipt["release"]
    p = WORK / ("restricted" if keys else "worker") / "taco.json"
    assert receipt["keys" if keys else "worker"] == sha256_file(p)
    return read(p)


def tasks(part):
    bank = []
    for domain, all_rows in [("math", load("math")), ("code", taco())]:
        bank.extend(
            dict(r, domain=domain)
            for r in [r for r in all_rows if r["part"] == part][:N]
        )
    assert len(bank) == len(set(x["id"] for x in bank)) == 2 * N
    return bank


def file(part, key, b, j):
    return HOME / f"{part}-{key}-{b}-{j}.json"


def request(part, key, b, j):
    assert part in ("train", "screen") and j in range(SHARDS)
    assert (part == "screen" and b == 0 and key in SOURCE) or (
        part == "train" and b in range(6) and key in ("gr8", "ms24")
    )
    members = tasks(part)[j::SHARDS]
    return members, hx([context(), members, part, key, b, j])


def outcomes(part, key, b, j):
    members, sig = request(part, key, b, j)
    result = read(file(part, key, b, j))
    assert result["config"] == sig and result["digest"] == hx(result["items"])
    assert [x["id"] for x in members] == [x["id"] for x in result["items"]]
    return result["items"]


def draw(part, key, b, j):
    from . import award_collect as c, recognition_infer as inf, math_generate as mg

    start = time.monotonic()
    members, sig = request(part, key, b, j)
    target = file(part, key, b, j)
    if target.exists():
        outcomes(part, key, b, j)
        return
    inf.setup()
    model, tok = mg.load_model(key)
    teacher = key == "ms24"
    prev = outcomes(part, "gr8", b, j) if teacher else []
    if teacher:
        sig2 = hx([sig, prev])
    else:
        sig2 = sig
    draws = 4 if key == "gr8" else 2
    batch = {"gr8": 24, "ms24": 2, "phi14": 16, "gemma412": 8}[key]
    rows = [
        (i, x, d) for i, x in enumerate(members) for d in range(1 if teacher else draws)
    ]
    all_items = []
    for k in range(0, len(rows), batch):
        pack = rows[k : k + batch]
        dest = target.with_suffix("") / f"{k}.json"
        if not dest.exists():
            texts = []
            seeds = []
            for i, x, d in pack:
                if teacher:
                    msg = c.choose(
                        x["question"],
                        [p["text"] for p in prev[i]["options"]],
                        x["domain"],
                    )
                else:
                    msg = c.solve(x["domain"], x)
                    seeds.append(
                        inf.seed(
                            x["domain"],
                            "award-mixed-" + part,
                            b,
                            x["id"],
                            "proposal",
                            key,
                            d,
                        )
                    )
                texts.append(inf.render(tok, key, msg))
            if teacher:
                vals = inf.score(model, tok, texts, choices=("1", "2", "3", "4"))
                data = [
                    dict(id=x["id"], pick=int(a.argmax()))
                    for (_, x, _), a in zip(pack, vals, strict=True)
                ]
            else:
                vals = inf.propose(model, tok, texts, seeds, 512)
                data = [
                    dict(id=x["id"], index=d, **v)
                    for (_, x, d), v in zip(pack, vals, strict=True)
                ]
            store(dest, dict(config=sig2, data=data))
        obj = read(dest)
        assert obj["config"] == sig2 and len(obj["data"]) == len(pack)
        all_items.extend(obj["data"])
        if k % (batch * 5) == 0:
            print(
                part,
                key,
                b,
                j,
                len(all_items),
                len(rows),
                time.monotonic() - start,
                flush=True,
            )
    output = all_items
    if not teacher:
        output = []
        for i, r in enumerate(members):
            vals = all_items[i * draws : (i + 1) * draws]
            assert [(v["id"], v["index"]) for v in vals] == [
                (r["id"], k) for k in range(draws)
            ]
            output.append(dict(id=r["id"], options=vals))
    store(
        target,
        dict(
            config=sig,
            digest=hx(output),
            items=output,
            job=os.environ["SLURM_JOB_ID"],
            parent=hx(prev),
        ),
    )


def grade(part, b):
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from .award_bank import clean, grade as evaluate

    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    keys = dict(load("math", True), **taco(True))
    accepted = []
    stats = Counter()
    for j in range(SHARDS):
        rows = tasks(part)[j::SHARDS]
        opts = outcomes(part, "gr8", b, j)
        if part == "train":
            picks = outcomes(part, "ms24", b, j)
            assert hx(opts) == read(file(part, "ms24", b, j))["parent"]
        else:
            a = outcomes(part, "phi14", b, j)
            z = outcomes(part, "gemma412", b, j)
        to_grade = []
        for i, r in enumerate(rows):
            entries = [("train" if part == "train" else "original", opts[i]["options"])]
            if part == "screen":
                entries.append(("shift", a[i]["options"] + z[i]["options"]))
            for label, cs in entries:
                assert len(cs) == 4 and all(u["id"] == r["id"] for u in cs)
                to_grade.append((i, r, label, cs))

        def one(item):
            i, r, label, cs = item
            return [
                k for k, v in enumerate(cs) if evaluate((r["domain"], v, keys[r["id"]]))
            ]

        cache = HOME / f"grades-{part}-{b}-{j}.json"
        sig = hx([context(), to_grade])
        if not cache.exists():
            with ThreadPoolExecutor(4) as pool:
                store(cache, dict(sig=sig, grades=list(pool.map(one, to_grade))))
        grades = read(cache)
        assert grades["sig"] == sig
        for (i, r, label, cs), good in zip(to_grade, grades["grades"], strict=True):
            domain = r["domain"]
            texts = [
                v["text"].strip() if domain == "math" else clean(v["text"]) for v in cs
            ]
            given = dict(
                id=r["id"],
                domain=domain,
                stem=r["question"],
                candidates=texts,
                k=4,
                pass_idxs=good,
                is_tie=len(good) > 1,
                label=label,
            )
            tag = label + "-" + domain
            stats[tag + "-pass" + str(len(good))] += 1
            if part == "train":
                pick = picks[i]["pick"]
                if pick not in good:
                    continue
                given["jud_idx"] = pick
                stats[tag + "-accepted"] += 1
                if len(set(texts[p] for p in good)) > 1:
                    stats[tag + "-ties"] += 1
            accepted.append(given)
        print(j, stats, flush=True)
    if part == "train":
        ok = all(
            stats["train-" + d + "-accepted"] >= 64
            and stats["train-" + d + "-ties"] >= 24
            for d in ("math", "code")
        )
    else:
        assert len(accepted) == len({(x["id"], x["label"]) for x in accepted}) == N * 4
        ok = all(stats["shift-" + d + "-pass1"] >= 60 for d in ("math", "code"))
    data = store(HOME / f"{part}-{b}-items.json", accepted)
    store(
        HOME / f"{part}-{b}.json",
        dict(source=context(), rows=data, stats=dict(stats), release=ok),
    )
    print("sufficient", ok)


def bank(part, b):
    m = read(HOME / f"{part}-{b}.json")
    path = HOME / f"{part}-{b}-items.json"
    assert m["release"] and m["source"] == context() and m["rows"] == sha256_file(path)
    return read(path)


def decide():
    from .award_screen import HOME as screen, source as config

    screen_report = read(screen / "report.json")
    assert screen_report["source"] == config()
    p = REPORT / "split-credit/result-joint.json"
    if not p.exists():
        print("No joint split result yet")
        return
    prior = read(p)
    assert all(
        v["source"] == sha256_file(p.parent / f"result-{k}.json")
        for k, v in prior["models"].items()
    )
    h = "split" if prior["strong"] else ("tail" if prior["reverse"] else "undecided")
    success = screen_report["advance"] and h != "undecided"
    store(
        HOME / "decision.json",
        dict(
            region=h,
            screen=sha256_file(screen / "report.json"),
            pilot=sha256_file(p),
            release=success,
        ),
    )
    print("localization", success, h)


if __name__ == "__main__":
    os.umask(0o077)
    a = sys.argv[1:]
    if a[0] == "grade":
        grade(a[1], int(a[2]))
    elif a[0] == "decide":
        decide()
    else:
        from .plus_generate import runtime

        with runtime(a[1]):
            draw(a[0], a[1], int(a[2]), int(a[3]))
