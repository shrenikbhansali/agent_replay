"""Independent checks for a forecast and two generations of ordered supervision."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import forecast_metrics as forecast
import generation_metrics as chain
import card_metrics as practice
import judge_prose_metrics as prose

HERE = Path(__file__).resolve().parent
TASKS = practice.PANELS[:-1]
N = practice.N[:-1]


def training(x):
    seed = x["judge"]
    assert seed.shape == (1664, 5) and np.isin(seed, [0, 1, 2]).all()
    a, b = seed[:, 1:3], seed[:, 3:]
    assert np.array_equal(a.sum(-1), b.sum(-1))
    flip = (a != b).any(-1)
    assert np.array_equal(flip, seed[:, 0] == 2)
    assert (a[flip] == [0, 1]).all() and (b[flip] == [1, 0]).all()
    assert (a[seed[:, 0] == 0, 0] == a[seed[:, 0] == 0, 1]).all()
    assert [(seed[:, 0] == k).sum() for k in (0, 1, 2)] == [1021, 129, 514]
    flow = []
    for y in x.get("students", []):
        assert y.shape == (1804, 9)
        tie, _, _, _, _, ok, same, change, used = y.astype(int).T
        assert np.isin(y[:, [0, 5, 6, 7, 8]], [0, 1]).all()
        assert np.isin(y[:, 1:5], [0, 1, 2]).all() and tie.sum() == 1036
        a, b = y[:, 1:3], y[:, 3:5]
        valid = (y[:, 1:5] != 2).all(1)
        equal = valid & (a.sum(1) == b.sum(1))
        altered = equal & (a != b).any(1)
        for q, w in ((ok, valid), (same, equal), (change, altered)):
            assert np.array_equal(q, w)
        assert (used <= same).all() and (change <= tie).all()
        c = Counter()
        for mode, mask in (("tie", tie == 1), ("single", tie == 0)):
            for name, signal in (
                ("asked", mask),
                ("pass", valid),
                ("match", equal),
                ("kept", used),
            ):
                c[mode + "_" + name] = int((mask & signal.astype(bool)).sum())
            c[mode + "_pass_replies"] = int((y[mask, 1:5] != 2).sum())
        assert used.sum() == 8 * (
            (c["tie_match"] + min(c["single_match"], c["tie_match"] // 2)) // 8
        )
        for idx, history in enumerate((a, b)):
            hit = (history == np.array([0, 1])).sum(1)
            c[f"before_{idx}"] = int(hit[valid & (tie > 0)].sum())
            c[f"kept_{idx}"] = int(hit[(used > 0) & (tie > 0)].sum())
        for u, v in zip(
            a[(used > 0) & (tie > 0)], b[(used > 0) & (tie > 0)], strict=True
        ):
            if (u != v).any():
                assert np.array_equal(u, v[::-1])
                c["predicted" if u[0] == 0 else "opposite"] += 1
            else:
                c["constant" if u[0] == u[1] else "common_priority"] += 1
        flow.append(dict(c))
    return flow


def calibration(doc):
    judges = doc["judges"]
    assert set(judges) == set(doc["held"]) | {"ms24", "o332"}
    mean = np.mean([judges[j]["d"] for j in doc["held"]])
    assert np.isclose(doc["common"], mean, atol=1e-12, rtol=0)
    for key, q in doc["forecasts"].items():
        m, r, t, mode = key.split("/")
        c = judges[m]
        d = (c["AB"] - c["BA"]) / 2
        assert d == c["d"]
        R = q["full"]
        assert R > 0 and q["zero"] == 0 and q["observed"] == c["AB"] * R
        assert q["common"] == doc["common"] * R and q["scaled"] == d * R
        for j in judges:
            assert doc["forecasts"]["/".join((j, r, t, mode))]["full"] == R
    assert len(doc["forecasts"]) == 72


def analyze(k, x, doc, brief=False):
    if k == "assignments":
        flow = training(x)
        assert not flow
        return dict(switched=int((x["judge"][:, 0] == 2).sum()))
    a, name = k.split("-")
    if a == "chain":
        flow = training(x)
        v = {}
        for j, t in enumerate(TASKS):
            assert x[t].shape == (len(flow), 5, N[j], 2, 2, len(chain.FIELDS))
            v[t] = chain.summary(x[t], 275511 + j, 200 if brief else 10000)
        return dict(flow=flow, panels=v)
    if a == "prose":
        return prose.analyze(x, 500 if brief else 30000)
    if a == "format":
        return practice.report(x, 0 if brief else 10000)
    assert a == "forecast" and name in ("new", "original")
    primary = name == "new"
    order = doc["held"] if primary else ["ms24", "o332"]
    data = {t: (x[t], x[t + "_all"]) for t in forecast.TASKS}
    for i, t in enumerate(forecast.TASKS):
        assert len(data[t][0]) == N[i] and len(data[t][1]) == (1319, 1000, 5710)[i]
    return forecast.study(
        data, doc, order, x["gsm"].shape[1], primary, b=200 if brief else 10000
    )


def report(k, v):
    if k.startswith("forecast"):
        for name, p in v["panels"].items():
            print(
                name,
                *[
                    (round(p[b]["expected"]["scaled"], 2), round(p[b]["H"]["mean"], 2))
                    for b in forecast.ENDPOINTS
                ],
            )
        for e, r in v["tests"].items():
            print(
                k,
                e,
                {
                    m: round(x["mae"]["mean"], 2)
                    for m, x in r["results"]["combined"].items()
                },
            )
    elif k.startswith("chain"):
        for name, p in v["panels"].items():
            x = p["values"]
            print(
                k,
                name,
                *[
                    round(x[m + "_" + a + "_" + b]["mean"], 2)
                    for m in chain.GROUPS
                    for a in chain.MODES
                    for b in ("C", "E")
                ],
            )
    elif k.startswith("prose"):
        for name, p in v["panels"].items():
            print(
                k,
                name,
                *[
                    round(p["scores"]["values"][a]["mean"], 2)
                    for a in ("C", "E", "AB_verbose", "BA_verbose")
                ],
            )
    elif k.startswith("format"):
        for name, p in v["panels"].items():
            print(
                k,
                name,
                *[
                    round(p["values"][a + "_direct_C"]["mean"], 2)
                    for a in practice.SETS
                ],
            )
    else:
        print(k, v)


def main():
    q = ArgumentParser()
    q.add_argument("--fast", action="store_true")
    q.add_argument("--write", type=Path)
    q.add_argument("--one")
    args = q.parse_args()
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ")
        assert (
            Path(name).name == name
            and sha256((HERE / name).read_bytes()).hexdigest() == h
        )
    doc = json.loads((HERE / "forecasts.json").read_text())
    calibration(doc)
    print("Verified all 72 frozen forecast entries.")
    keys = json.loads((HERE / "series.json").read_text())
    if args.one:
        assert args.one in keys
    for key in keys:
        if args.one and args.one != key:
            continue
        with np.load(HERE / (key + ".npz"), allow_pickle=False) as f:
            result = analyze(key, dict(f), doc, args.fast)
        report(key, result)
        if args.write:
            args.write.mkdir(parents=True, exist_ok=True)
            (args.write / (key + ".json")).write_text(
                json.dumps(result, sort_keys=True, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
