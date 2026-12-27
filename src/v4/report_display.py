"""A reproducible study of the finite limits of position corrections on visible options."""

from itertools import product, combinations
import argparse
import numpy as np

from tiebench import ROOT, load_json, save_json, sha256_file, hx
from tiebench import display as d

PLAN = "bbd5fcdfdf4cff48946972a76ccdf9da3c9490fd5d772d38dc1d199132fd5a9a"
DATA = "d2642e1b1700d9f9a8d0bae59fd9809c22e8c74199e5f5400f38b53634933198"
ALGO = "83bd6f2dbafe2d8cbe7d52ff22567b81524b10021c9b3f56caf7804c15ef91ff"
TASKS = {"h4": 649, "prm": 294}
MODELS = ("qwen3", "o37")
SEEDS = (119301, 119302, 119303)
SCALES = ("mean", "sum")
OUT = ROOT / "results/v4/visible/limits.json"


def read():
    path = ROOT / "results/program/1232/all.json"
    assert sha256_file(path) == DATA
    orig = load_json(path)
    bank, proofs = {}, {}
    for job, r in orig["runs"].items():
        m, s, t, arm = r["args"]
        assert job == str(r["job"]) and m == r["model"] and int(s) + 119300 == r["seed"]
        k = (m, t, arm, r["seed"])
        assert k not in bank
        bank[k] = {}
        for env, n in TASKS.items():
            info = r["score"]["spider_oq"]["rankings"][env]
            assert info["rows"] == n and 0 <= info["error"] < 0.025
            assert proofs.setdefault((m, env), info["data"]) == info["data"]
            margins = np.asarray(r["differences"][env])
            assert margins.shape == (n, 2, 2) and np.isfinite(margins).all()
            for j, name in enumerate(SCALES):
                z = info["rates"][name]
                x = margins[:, :, j]
                assert hx(x.tolist()) == z["digest"]
                assert (x > 0).sum(0).tolist() == z["correct"]
                assert (x == 0).sum(0).tolist() == z["ties"]
                bank[k][env, name] = x
    assert len(bank) == 26
    for tag, m, t, env in product(SCALES, MODELS, TASKS, TASKS):
        prior = orig["results"]["/".join((t, env, m))]
        assert prior["n"] == TASKS[env] and prior["seeds"] == list(SEEDS)
        runs = {}
        for arm in ("base", "first", "last"):
            trials = SEEDS[:1] if arm == "base" else SEEDS
            x = np.stack(
                [bank[m, "raw" if arm == "base" else t, arm, seed][env, tag] for seed in trials]
            )
            val = (x > 0) + 0.5 * (x == 0)
            for key, y in (
                ("accuracy", val.mean((1, 2))),
                ("D", (val[:, :, 0] - val[:, :, 1]).mean(1)),
            ):
                label = ("sum_" if tag == "sum" else "") + key
                np.testing.assert_allclose(
                    100 * y, prior["arms"][arm][label]["by_seed"], rtol=0, atol=1e-10
                )
            runs[arm] = x
        yield tag, "/".join((t, env, m)), runs


def single(x, eps):
    out = d.same_reader(x, eps)

    def pct(z):
        return float(100 * ((z > 0) + 0.5 * (z == 0)).mean())

    out.update(raw=pct(x), average=pct(x.mean(1)))
    return out


def total(rows):
    keys = ("n", "minimum", "before", "protected", "impossible", "correct_left", "correct_right")
    if "n" not in rows[0]:
        return {k: total([a[k] for a in rows]) for k in rows[0]}
    out = {k: sum(z[k] for z in rows) for k in keys if k in rows[0]}
    if "raw" in rows[0]:
        out.update({k: float(np.mean([z[k] for z in rows])) for k in ("raw", "average")})
    return out


def compare(a, b, eps):
    items = [d.between(x, y, eps) for x, y in zip(a, b, strict=True)]
    return dict(by_seed=items, pooled=total(items))


def cell(roles, eps):
    within = {}
    for k, x in roles.items():
        rows = [single(z, eps) for z in x]
        within[k] = dict(by_seed=rows, pooled=total(rows), ensemble=single(x.mean(0), eps))
    x, y = roles["first"], roles["last"]
    full = compare(x, y, eps)
    full["ensemble"] = d.between(x.mean(0), y.mean(0), eps)
    full["replicated"] = d.stability(x, y, eps)
    i, j = np.array(list(combinations(range(len(x)), 2))).T
    return dict(
        within=within, contrast=full, first=compare(x[i], x[j], eps), last=compare(y[i], y[j], eps)
    )


def run(check):
    assert sha256_file(ROOT / "prereg/v4_visible_limit.md") == PLAN
    assert sha256_file(d.off.__file__) == ALGO
    src = dict(
        plan=PLAN,
        data=DATA,
        offsets=ALGO,
        display=sha256_file(d.__file__),
        implementation=sha256_file(__file__),
    )
    grid = {s: {} for s in SCALES}
    for tag, key, roles in read():
        eps = 0.001 if tag == "mean" else 0.1
        z = cell(roles, 0)
        grid[tag][key] = dict(exact=z, eps=eps, tolerant=cell(roles, eps))
        r = z["contrast"]["pooled"]
        h = z["contrast"]["replicated"]
        f = r["four"]
        m = r["average"]
        print(
            tag,
            key,
            "four",
            f["n"],
            f["before"],
            f["minimum"],
            f["impossible"],
            "center",
            m["minimum"],
            "null",
            *[z[k]["pooled"]["average"]["minimum"] for k in ("first", "last")],
            "rep",
            h["first"]["opposite"],
            h["second"]["opposite"],
            h["average"]["opposite"],
        )
    out = dict(hashes=src, grid=grid, seeds=list(SEEDS))
    if check:
        assert out == load_json(OUT)
    else:
        save_json(OUT, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
