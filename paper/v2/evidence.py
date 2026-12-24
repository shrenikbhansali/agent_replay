"""Checks on public, anonymized records. Only NumPy and the standard library are required."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

import assignment
import sys
import priority
import consequences
import extensions
import generalization
import implications
import campaign

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INDEX = HERE / "evidence.json"
SQL = {"spider": "Spider", "bird": "BIRD"}
MATH = {"gsm": "GSM8K", "svamp": "SVAMP"}
MODEL = {"o37": "OLMo", "qwen3": "Qwen", "gemma412": "Gemma", "ms24": "Mistral"}
PAIR = ("o37", "qwen3")
N = dict(spider=1034, bird=1534, gsm=1319, svamp=1000)
NC = dict(spider=305, bird=457, gsm=87, svamp=42)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read():
    assert __debug__, "Do not disable the evidence checks."
    items = json.loads(INDEX.read_text())
    cards = {}
    for key, spec in items.items():
        path = (ROOT / spec["path"]).resolve()
        assert path.is_relative_to(ROOT / "results/program")
        if sha(path) != spec["sha256"]:
            raise ValueError(f"Source changed for {key}, {path.name}")
        cards[key] = json.loads(path.read_text())
    return cards


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)


@lru_cache(maxsize=4)
def draws(groups, n, study):
    labels, ids = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(study)
    def get(k):
        return rng.multinomial(k, np.full(k, 1/k), 10000)
    return ids, get(len(labels)), get(n)


def check(stat, values, groups, study, mask=None):
    """Sum over clusters, then divide by the total number of sampled questions."""
    y = np.atleast_2d(np.array(values, float))
    close(stat["mean"], 100*y.mean())
    close(stat["by_seed"], 100*y.mean(axis=1))
    ids, tasks, seeds = draws(tuple(groups), len(y), study)
    if mask is not None:
        ids = ids[mask]
    assert y.shape[1] == len(ids)
    sums = np.stack([np.bincount(ids, weights=row, minlength=tasks.shape[1]) for row in y])
    denominator = tasks @ np.bincount(ids, minlength=tasks.shape[1])
    assert min(denominator) > 0
    each = (tasks @ sums.T) / denominator[:, None]
    for key, sample in (("interval", (each*seeds).sum(axis=1)/len(y)),
                        ("fixed_seeds", each.mean(axis=1))):
        close(stat[key], np.percentile(sample*100, [2.5, 97.5]))


def runs(d):
    for job, row in d["runs"].items():
        assert job == row["job"] and job != row["verifier"]
        assert len(row["check"]) == len(row["manifest"]) == 64
        yield row


def inventory(ds, role):
    if role == "base":
        assert ds is None
        return
    assert ds["fixed"]["copies"] == 1882
    assert ds["fixed"]["steps"] == 384 and ds["fixed"]["n"] == 3072
    if role in ("A", "B"):
        assert ds["by_label"] == ([1536, 346] if role == "A" else [346, 1536])
    else:
        assert sorted(ds["by_label"]) == [940, 942]


def single(d):
    assert d["views"][1::2] == ["A_o37", "A_qwen3", "A_gemma412"]
    assert d["columns"][:2] == ["success", "copy"]
    grid = {}
    fixed = {}
    for row in runs(d):
        model, _, role = row["args"]
        ds = row["inputs"]
        inventory(ds, role)
        if role != "blank":
            key = model, row["seed"]
            for k in ("inputs", "fixed", "stats"):
                assert fixed.setdefault((key, k), ds[k]) == ds[k]
        for env, values in row["result"].items():
            k = (env, model, row["seed"], role)
            assert k not in grid
            y = np.array(values["outcomes"])
            assert y.shape == ({"spider": 1063, "bird": 294}[env], 7, 5)
            grid[k] = y[:, 1::2]-y[:, 2::2]
    for name, obj in d["effects"].items():
        env, model = name.split("/")
        g = d["panels"][env]["groups"]
        v = np.stack([(grid[env, model, i, "A"]-grid[env, model, i, "B"])/2 for i in obj["seeds"]])
        for j, metric in enumerate(["success", "copy"]):
            check(obj["role"]["average"][metric], v[:, :, :, j].mean(2), g, 1212)
            for h, adviser in enumerate(d["advisers"]):
                check(obj["role"][adviser][metric], v[:, :, h, j], g, 1212)
        if "balanced" in obj:
            zero = np.stack([grid[env, model, i, "balanced"] for i in obj["balanced"]["seeds"]])
            check(obj["balanced"]["letter"], zero[:, :, :, 1].mean(2), g, 1212)


def disagreement(panel):
    solvers = [panel["proposals"][s] for s in PAIR]
    sign = np.subtract(*(s["correct"] for s in solvers))
    mask = (sign != 0) & ~np.logical_or(*(s["missing"] for s in solvers))
    valid = mask & np.logical_and(*(s["valid"] for s in solvers))
    return sign, mask, valid


def tags(d, plan):
    assert d["views"] == ["oqA", "oqB", "qoA", "qoB", "o37A", "o37B", "gemma412A", "gemma412B"]
    assert d["columns"][:6] == ["success", "valid", "strict", "copy_o", "copy_q", "copy_g"]
    grid = {}
    fixed, states = {}, {}
    for row in runs(d):
        env, m, _, role = row["args"]
        k = row["seed"]
        inventory(row["inputs"], role)
        assert states.setdefault((m, k, role), row["weights"]) == row["weights"]
        if role != "base":
            for key in ("inputs", "fixed", "stats"):
                val = row["inputs"][key]
                assert fixed.setdefault((m, k, key), val) == val
        y = np.asarray(row["outcomes"])
        assert y.shape == (N[env], 8, 9)
        assert (env, m, k, role) not in grid
        grid[env, m, k, role] = y
    for name, row in d["effects"].items():
        env, m = name.split("/")
        result = row["terms"]
        panel = d["panels"][env]
        sign, use, valid = disagreement(panel)
        assert use.sum() == NC[env] and use.nonzero()[0].tolist() == plan["data"][env]["selected"]
        assert valid.sum() == {"spider": 168, "bird": 167}[env]
        assert sum(panel["scorable"]) == {"spider": 1034, "bird": 1516}[env]
        g = np.array(panel["groups"])
        # Each row is a separate counterfactual in a fixed order. First average the
        # two orders, then the two training runs with opposite letter conventions.
        favor_o, favor_q, literal, gemma, place, copies = [], [], [], [], [], []
        for s in row["seeds"]:
            a, b = [grid[env, m, s, role] for role in ("A", "B")]
            o = np.stack([a[:, 0], a[:, 2], b[:, 1], b[:, 3]], axis=1)
            q = np.stack([a[:, 1], a[:, 3], b[:, 0], b[:, 2]], axis=1)
            favor_o.append(o[:, :, 0].mean(1))
            favor_q.append(q[:, :, 0].mean(1))
            literal.append((o[:, :, 3]*q[:, :, 4]).mean(1))
            gemma.append((a[:, 6, 5]-a[:, 7, 5]+b[:, 7, 5]-b[:, 6, 5])/2)
            place.append(sign*(o[:, 0, 0]+q[:, 0, 0]+o[:, 2, 0]+q[:, 2, 0] -
                               o[:, 1, 0]-q[:, 1, 0]-o[:, 3, 0]-q[:, 3, 0])/4)
            copies.append(np.abs(o[:, :, 0]-q[:, :, 0]).mean(1))
        x, z = np.array(favor_o), np.array(favor_q)
        for label, y in (("o_favored", x), ("q_favored", z), ("o_minus_q", x-z),
                         ("success_switched", copies)):
            check(result["all"][label], y, g, 1217)
        good, bad = np.where(sign > 0, x, z), np.where(sign > 0, z, x)
        for key, y in (("good", good), ("bad", bad), ("effect", good-bad), ("position_effect", place),
                       ("success_switched", copies), ("obey_both", literal)):
            check(result["conflict"][key], np.array(y)[:, use], g[use], 1217)
        for key, mask in (("executable", valid), ("omit_dates", use & ~np.asarray(panel["time"], bool))):
            check(result["other"][key], (good-bad)[:, mask], g[mask], 1217)
        check(result["gemma412"]["copy"], gemma, g, 1217)
        for role, item in row["contrasts"].items():
            data = np.stack([grid[env, m, s, role] for s in item["seeds"]])
            raw = (data[:, :, [0, 2], 0]-data[:, :, [1, 3], 0]).mean(2)*sign
            check(item["unconditional_letter"], raw[:, use], g[use], 1217)

def live(d, dual):
    grid = {}
    for row in runs(d):
        env = row["args"][0]
        m = row["model"]
        role = row["args"][-1] if dual else row["source"][-1]
        y = np.array(row["outcomes"])
        z = np.array(row["probe"])
        p = d["panels"][env]
        assert len(y) == len(p["groups"]) == {"unseen": 134, "test": 500, "alf": 212, "shop": 384}[env]
        assert len(z) == sum(p["eligible"])
        key = env, m, row["seed"], role
        assert key not in grid
        grid[key] = (y[:, :, 0], z[:, :, 0] if dual else z[:, 0])
    for name, obj in d["effects" if dual else "contrasts"].items():
        env, m = name.split("/")[:2]
        p = d["panels"][env]
        g = np.array(p["groups"])
        use = np.array(p["eligible"], bool)
        result = obj["estimates"]

        def pair(arm, j):
            return np.stack([grid[env, m, k, arm][j] for k in obj["seeds"]])

        if dual:
            def half(j):
                x = (pair("A", j)-pair("B", j))/2
                return x[:, :, 0]-x[:, :, 1]
            check(result["responses"]["both"], half(1), g[use], 1216)
            check(result["success"], half(0), g, 1216)
        else:
            a, b = name.split("/")[-1].split("_vs_")
            y = pair(a, 0)-pair(b, 0)
            check(result["response"]["both"], pair(a, 1)-pair(b, 1), g, 1214, use)
            for j, key in enumerate(("none", "cue")):
                check(result["success"][key], y[:, :, j], g, 1214)


def verify(d):
    assert assignment.check(3) == assignment.check(2) == 2
    campaign.verify(d, sys.modules[__name__])
    priority.verify(d, sys.modules[__name__])
    for module in (consequences, generalization, extensions, implications):
        module.verify(d, sys.modules[__name__])
    single(d["single"])
    tags(d["tags"], d["plan"])
    live(d["actions"], False)
    live(d["live"], True)
    print(f"Verified {len(d)} input cards, record counts, paired effects and intervals.")


if __name__ == "__main__":
    verify(read())
