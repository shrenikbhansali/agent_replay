"""Reconstruct additional readers and answer-interface controls from paired flags."""
import base64
from collections import defaultdict
import json
import zlib
import numpy as np

MODELS = ("gemma412", "ms24")
CHOICE = {"arc": "ARC-C", "csqa": "CSQA", "pro": "MMLU-Pro"}
SIZES = (1172, 1221, 12032)
ORDERS = ["oq", "qo"]


def recipients(cards, audit):
    item = cards["recipients"]
    assert item["plain"] == ORDERS and "src/tekken1227.py" in item["sources"]
    fixed, fits = {}, {}
    for row in audit.runs(item):
        model, number, policy = row["args"]
        seed = row["seed"]
        assert 119300+int(number) == seed
        if policy not in ("first", "last", "equal"):
            continue
        assert model in MODELS
        training = row["inputs"]
        info = training["fixed"]
        assert info["copies"] == info["stats"]["n"] == 4*1482
        assert info["population"] == cards["ties"]["training"]
        assert training["tie_choices"] == {"first": [2812, 0], "last": [0, 2812], "equal": [1406, 1406]}[policy]
        token = (model, seed)
        shared = [info, row["trainable"], row["weights"]["before"]]
        assert fixed.setdefault(token, shared) == shared
        assert row["weights"]["before"] != row["weights"]["after"]
        assert (model, seed, policy) not in fits
        fits[model, seed, policy] = row["outcomes"]
    for env, panel in item["panels"].items():
        assert panel["indices"] == cards["case"]["panels"][env]["indices"]
        assert panel["correct"] == cards["case"]["panels"][env]["correct"]
        assert len(panel["indices"]) == audit.NC[env]
        direction = np.subtract(*np.asarray(panel["correct"], int).T)
        assert np.isin(direction, (-1, 1)).all()
        sql = env in audit.SQL
        groups = np.asarray(panel["groups"])
        for m in MODELS:
            result = item["results"][env+"/"+m+"/position"]
            seeds = result["seeds"]["first"]
            assert seeds == result["seeds"]["last"]
            scores = {}
            for role in ("first", "last"):
                both = np.asarray([[fits[m, s, role][env][k] for k in ORDERS] for s in seeds])
                a, b = both.transpose(1, 0, 2, 3)
                rec = result["arms"][role]["conflict"]
                for j, k in ((0 if sql else 9, "D"), (4, "strict_D")):
                    change = (a[..., j]-b[..., j])*direction
                    audit.check(rec[k], change, groups, 1223)
                    scores[role, k] = change
                if not sql:
                    for j, k in ((8, "truncation"), (6, "sql")):
                        audit.close(rec[k]["mean"], 100*both[..., j].mean())
            for k in ("D", "strict_D"):
                value = (scores["first", k]-scores["last", k])/2
                audit.check(result["effect"]["conflict"][k], value, groups, 1223)
                if sql:
                    valid = np.asarray(panel["valid"], bool)
                    audit.check(result["effect"]["executable"][k], value[:, valid], groups[valid], 1223)


def release(cards, audit):
    index = json.loads(audit.INDEX.read_text())
    assert index["collection"]["sha256"] == cards["recount"]["release"]
    assert index["external"]["sha256"] == cards["externalcheck"]["inventory"]
    assert cards["collection"]["job"] != cards["recount"]["job"]
    assert cards["external"]["job"] != cards["externalcheck"]["job"]
    h4 = cards["collection"]["data"]["ultra"]["released"]
    for split, total, n, flip in (("train", 61135, 61113, 17372), ("test", 1000, 1000, 287)):
        part = h4[split]
        assert part["flow"]["records"] == total and part["flow"]["included"] == n
        for k in ("aligned", "first_matches", "score_matches"):
            assert part["all"][k] == n
        assert part["all"]["first_last_distinct"] == flip == part["all"]["picked_first"]
        for k in ("aligned", "first_matches", "score_matches", "first_last_distinct"):
            assert all(sum(row.get(k, 0) for row in part[level].values()) == part["all"][k]
                       for level in ("by_origin", "by_score"))
    prm = cards["collection"]["data"]["prm"]
    for phase, total, count in (("phase1", 15441, 2194), ("phase2", 696998, 33048)):
        pop = prm[phase+"_train"]["all"]
        assert pop["steps"] == total and pop["distinct_top"] == count
        assert sum(v for k, v in pop.items() if k.startswith("chosen_")) == count
    assert prm["phase2_train"]["all"]["chosen_missing"] == 33048
    enrolled = cards["external"]["data"]
    for key, flips, n in (("h4", 286, 649), ("prm", 683, 294)):
        rows = enrolled["train"][key]
        assert rows["selected"] == 1024 and rows["distribution"]["changed"] == flips
        assert enrolled["test"][key]["selected"] == n


def unpack(value, n, free):
    data = zlib.decompress(base64.b64decode(value, validate=True))
    length = n*2
    size = (2 if free else 5)*length
    assert len(data) == size
    bits = np.frombuffer(data[:length], np.uint8)[:, None]
    flags = np.unpackbits(bits, axis=1, bitorder="little").astype(int)
    assert not flags[:, 7:].any()
    if free:
        lengths = np.frombuffer(data[length:], np.uint8)
        assert lengths.min() > 0 and lengths.max() <= 32
        assert (flags[:, 0] <= flags[:, 3]).all()
        assert (flags[:, 4] == flags[:, 0]*flags[:, 5]).all()
        assert (flags[:, 6]+flags[:, 3] <= 1).all()
    else:
        assert not flags[:, 5:].any() and np.frombuffer(data[length:], "<u4").max() <= 10**7
    return flags.reshape(n, 2, 8)


def check_interval(record, values, ids, audit):
    """Reproduce the two independent random streams used in the MC experiments."""
    grouped, index = np.unique(ids, return_inverse=True)
    n = len(grouped)
    y = np.stack(values)
    ncol, ns, length = y.shape
    assert length == len(index) and n > 1
    c = np.bincount(index)
    x = np.stack([np.bincount(index, weights=u) for u in y.reshape(-1, length)])
    r1, r2 = [np.random.default_rng(key) for key in np.random.SeedSequence(1224).spawn(2)]
    draws = []
    for start in range(0, 10000, 500):
        counts = r1.multinomial(n, np.ones(n)/n, 500)
        seeds = r2.multinomial(ns, np.ones(ns)/ns, 500)
        by_seed = (x@counts.T.astype(float)).reshape(ncol, ns, 500)/(counts@c)
        draws.append((by_seed*seeds.T).sum(1)/ns)
    intervals = np.percentile(np.concatenate(draws, axis=1)*100, (2.5, 97.5), axis=1)
    for j, row in enumerate(record):
        audit.close(row["mean"], y[j].mean()*100)
        audit.close(row["by_seed"], y[j].mean(1)*100)
        audit.close(row["interval"], intervals[:, j])


def choice(cards, audit):
    source = cards["ties"]["runs"]
    for kind in ("letters", "free", "digits"):
        data = cards[kind]
        free = kind == "free"
        grid = {}
        for row in audit.runs(data):
            m, _, field, role = row["args"]
            if field != "sql" or role not in ("first", "last"):
                continue
            assert row.get("views", data.get("orders")) == ORDERS
            link, = row["repeated"]
            original = source[link["job"]]
            assert link["check"] == original["check"]
            assert all(row[k] == original[k] for k in ("inputs", "weights", "model", "seed"))
            assert original["args"][-1] == role
            grid[m, role, row["seed"]] = row["outcomes"]
        for (env, _), n, expected in zip(CHOICE.items(), SIZES,
                                       (295, 325, 3417) if kind == "digits" else (210, 258, 3822), strict=True):
            panel = data["panels"][env]
            if free:
                assert all(v == cards["letters"]["panels"][env][k] for k, v in panel.items())
            assert panel["n"] == n and np.all(panel["present"])
            direction = np.subtract(*np.asarray(panel["correct"], int).T)
            use = (direction != 0)
            assert use.sum() == panel["conflict"] == expected
            units = np.asarray(panel["groups"]) if free else np.arange(n)
            observed, checks = [], []
            for model in audit.PAIR:
                name = env+"/"+model+"/sql"
                cell = data["results"][name]
                trials = cell["seeds"]["first"]
                assert trials == cell["seeds"]["last"]
                if free:
                    summary = cell["conflict"]
                else:
                    summary = cell["estimates"]["conflict"]["stats"]
                ys = []
                for role in ("first", "last"):
                    y = np.stack([unpack(grid[model, role, s][env], n, free) for s in trials])
                    ys.append(y)
                    score = y[..., 0]
                    contrast = (score[:, :, 0]-score[:, :, 1])*direction
                    arm = cell["arms"][role]
                    audit.close(arm["conflict"]["D"]["mean"], 100*contrast[:, use].mean())
                    audit.close(arm["all"]["success"]["mean"], 100*score.mean())
                    if free:
                        for k, j in (("valid", 3), ("truncated", 6)):
                            audit.close(arm["all"][k]["mean"], 100*y[..., j].mean())
                a, b = ys
                audit.close(summary["valid" if free else "compliant"]["mean"],
                            50*(a[:, use, :, 3]+b[:, use, :, 3]).mean())
                raw = (a[:, :, 0]-a[:, :, 1]-b[:, :, 0]+b[:, :, 1])/2*direction[None, :, None]
                observed.append(raw[:, use, 0])
                checks.append(summary["D"])
                if free:
                    checks.append(summary["strict_D"])
                    observed.append(raw[:, use, 4])
                    extra = cards["format"]["results"][name]
                    both = (a[..., 3]*b[..., 3]).all(2)
                    audit.close(extra["pairs"]["share.both"], both[:, use].sum())
                    audit.close(extra["conflicts"]["effect.both"]["mean"], 100*(raw[..., 0]*both)[:, use].mean())
            check_interval(checks, observed, units[use], audit)


def verify(cards, audit):
    recipients(cards, audit)
    release(cards, audit)
    choice(cards, audit)


def tables(cards, writer):
    readers, choices, answers = [], [], []
    for env, title in {**writer.SQL, **writer.MATH}.items():
        for m in MODELS:
            row = cards["recipients"]["results"][env+"/"+m+"/position"]
            x = row["effect"]
            readers.append([title, writer.MODEL[m], writer.NC[env], *[writer.point(row["arms"][r]["conflict"]["D"])
                            for r in ("first", "last")], writer.with_ci(x["conflict"]["D"]),
                            writer.with_ci(x["conflict"]["strict_D"]),
                            writer.point(x["executable"]["D"]) if env in writer.SQL else "--"])
    for env, title in CHOICE.items():
        for m in writer.PAIR:
            name = env+"/"+m+"/sql"
            prefix = [title, writer.MODEL[m]]
            entry = list(prefix)
            for key in ("digits", "letters", "free"):
                row = cards[key]["results"][name]
                if key != "free":
                    conflict = row["estimates"]["conflict"]
                    item = conflict["stats"]
                    entry += [conflict["n"], writer.with_ci(item["D"]), writer.value(item["compliant"]["mean"], 1)]
                else:
                    entry += [writer.with_ci(row["conflict"]["D"]), writer.value(row["conflict"]["valid"]["mean"])]
                    v = cards["format"]["results"][name]
                    a, b = [row["arms"][k]["all"] for k in ("first", "last")]
                    full = [writer.value(d[k]["mean"]) for k in ("success", "valid", "truncated") for d in (a, b)]
                    answers.append([*prefix, *full, v["counts"]["same"], writer.with_ci(v["same"]["valid"]),
                                    v["pairs"]["share.both"], writer.point(v["conflicts"]["effect.both"])])
            choices.append(entry)
    writer.tex("recipients", readers)
    writer.tex("choices", choices)
    writer.tex("formats", answers)
