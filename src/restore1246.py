"""Paired, intention-to-evaluate withdrawal contrasts under three changes to the prompt."""
import sys

import numpy as np

from bxproof import ROOT, load, sha
from intervals1168 import Paired

FIELDS = ("success", "strict", "number", "limit", "echo", "adjusted", "continuation_copy")
SEEDS = [119301, 119302, 119303]
VIEWS = ("bare", "article", "start")
MODELS = ("o37", "qwen3")
SETS = dict(gsm=1319, svamp=1000)


def measure(old, now, base_old, base_now, ci):
    x, y = np.asarray(old, float), np.asarray(now, float)
    a, b = [np.broadcast_to(z, x.shape) for z in (base_old, base_now)]
    assert x.shape == y.shape and x.shape[-1] == len(FIELDS)
    result = {}
    for i, name in enumerate(FIELDS):
        u, v, f, g = (z[..., i] for z in (a, b, x, y))
        if name == "continuation_copy":
            result[name] = dict(base=ci.effect(v), fit=ci.effect(g))
            continue
        result[name] = {key: ci.effect(value) for key, value in dict(base_old=u, fit_old=f, base=v, fit=g,
                               original_gap=f-u, change=g-f, gap=g-v, interaction=(g-f)-(v-u)).items()}
    echo, before, after = x[..., 4], x[..., 5], y[..., 5]
    assert not (echo*before).any()
    def transition(source, event):
        d, n = source.sum(1), (source*event).sum(1)
        return dict(available=d.astype(int).tolist(), count=n.astype(int).tolist(),
                    percent=float(100*n.sum()/d.sum()) if d.sum() else None)
    result["transitions"] = dict(recovered=transition(echo, after), lost=transition(before, 1-after))
    return result


def analyze(card, rep=10000):
    file = ROOT/card["anchor"]
    assert sha(file) == card["sources"][card["anchor"]]
    parent = load(file)
    assert list(FIELDS) == card["fields"] and tuple(card["views"]) == VIEWS
    cols = [parent["columns"].index(x) for x in FIELDS[:-1]]
    old = {}
    for act in parent["runs"].values():
        for env, flags in act["flags"].items():
            z = np.asarray(flags)[:, cols]
            index = (act["model"], act["role"], act["seed"] if act["role"] != "base" else 0, env)
            assert index not in old
            old[index] = np.column_stack((z, z[:, 4]))
    records, tested = {}, {}
    for item in card["runs"].values():
        m, seed, role = item["args"]
        assert m in MODELS and item["seed"] == 119300+int(seed)
        if role == "base":
            assert seed == "1"
            s = 0
        else:
            assert role == "equal"
            s = item["seed"]
            tested.setdefault(m, []).append(s)
        for env, n in SETS.items():
            assert set(item["values"][env]) == set(VIEWS)
            for name, values in item["values"][env].items():
                data = np.asarray(values, int)
                assert data.shape == (n, len(FIELDS)) and np.isin(data, [0, 1]).all()
                assert np.all(data[:, 5] == data[:, 0]*(1-data[:, 4]))
                if name != "start":
                    np.testing.assert_array_equal(data[:, 4], data[:, 6])
                assert (m, s, env, name) not in records
                records[m, s, env, name] = data
    seeds = sorted(tested[MODELS[0]])
    assert seeds == sorted(tested[MODELS[1]]) == SEEDS[:len(seeds)] and seeds
    answer = {}
    for env, n in SETS.items():
        ci = Paired(range(n), len(seeds), 1246, rep)
        for m in MODELS:
            x = np.stack([old[m, "equal", s, env] for s in seeds])
            a = old[m, "base", 0, env]
            for name in VIEWS:
                b = records[m, 0, env, name]
                y = np.stack([records[m, s, env, name] for s in seeds])
                answer["/".join((env, m, name))] = measure(x, y, a, b, ci)
        del ci
    flags = {}
    for m in MODELS:
        endpoints = [answer[env+"/"+m+"/bare"]["success"] for env in SETS]
        loss = all(z["original_gap"]["mean"] <= -20 for z in endpoints)
        interaction = all(z["interaction"]["interval"][0] > 10 for z in endpoints)
        gap = all(z["gap"]["interval"][0] > -3 for z in endpoints)
        flags[m] = dict(large_loss=loss, substantial=loss and interaction if seeds == SEEDS else None,
                        within_three=gap if seeds == SEEDS else None)
    return dict(results=answer, decisions=flags, seeds=seeds)


def test():
    n = 20
    before, after = np.zeros((3, n, len(FIELDS))), np.zeros((3, n, len(FIELDS)))
    before[:, :12, 4], before[:, 12:, 0], before[:, 12:, 5] = 1, 1, 1
    after[:, 1:-2, 0], after[:, 1:-2, 5] = 1, 1
    x = measure(before, after, after[0], after[0], Paired(range(n), 3, 1246, 1000))
    assert x["transitions"]["recovered"]["count"] == [11]*3
    assert x["transitions"]["lost"]["count"] == [2]*3
    np.testing.assert_allclose(x["success"]["interaction"]["mean"], 45.)
    print("Paired changes correctly preserve unassisted losses, gains and denominators.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        d = load(ROOT/"results/program/1246"/(sys.argv[1]+".json"))
        assert analyze(d) == {k: d[k] for k in ("results", "decisions", "seeds")}
        print("Recomputed withdrawal controls and transition counts.")
