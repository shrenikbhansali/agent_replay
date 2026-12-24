"""Public-data cross-checks. No environment, model files, or scheduler required."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INDEX = HERE / "evidence.json"
ENV = {"alf": "ALFWorld", "shop": "WebShop"}
SQL = {"spider": "Spider", "bird": "BIRD"}
MODEL = {"o37": "OLMo", "qwen3": "Qwen", "phi14": "Phi-4"}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read():
    cards = {}
    for name, record in json.loads(INDEX.read_text()).items():
        path = (ROOT / record["path"]).resolve()
        assert path.is_relative_to(ROOT / "results/program")
        if sha(path) != record["sha256"]:
            raise ValueError(f"Source changed for {name}, {path.name}")
        cards[name] = json.loads(path.read_text())
    return cards


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-7)


def intervals(values, groups, seed, rep=10000):
    """Reconstruct the percentile intervals from paired outcomes and group IDs."""
    a = np.atleast_2d(np.asarray(values, float))
    g, ids = np.unique(groups, return_inverse=True)
    total = np.column_stack([a[:, ids == i].sum(axis=1) for i in range(len(g))])
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(g), np.full(len(g), 1/len(g)), size=rep)
    freq = rng.multinomial(len(a), np.full(len(a), 1/len(a)), size=rep)
    samples = ((w @ total.T) * freq).sum(axis=1) / (w @ np.bincount(ids)) / len(a)
    return np.percentile(samples * 100, [2.5, 97.5])


def interactive_check(d):
    for e, n in [("alf", 212), ("shop", 384)]:
        group = d["units"][e]
        assert len(group) == n and len(set(group)) == {"alf": 36, "shop": 151}[e]
        data = {}
        for run in d["runs"].values():
            env, m, k, donor, arm, log, subset, mode = run["args"]
            if (env, m, donor, arm, subset) != (e, "qwen3", "o37", "A", "common"):
                continue
            assert run["job"] != run["verifier"]
            seq = np.asarray(run["outcomes"])
            assert seq.shape[:2] == (n, 2)
            data.setdefault((log, mode), {})[k] = seq[:, :, 0]
        vs = {}
        for (log, mode), items in data.items():
            y = np.stack([items[k] for k in sorted(items)])
            assert y.shape == (3, n, 2)
            close(y.sum(axis=1), d["outcomes"][f"{e}/qwen3/o37/A/common/{log}/{mode}"]["wins"])
            vs[log, mode] = y
        shown = vs["cue", "cue"] - vs["none", "cue"]
        hidden = vs["cue", "none"] - vs["none", "none"]
        for name, x in [("collection_cue", shown), ("collection_none", hidden), ("D", hidden-shown)]:
            import_key = f"{e}/qwen3/o37/A/common/{name}"
            for i, v in enumerate(("none", "cue")):
                number = d["contrasts"][import_key]["success"][v]
                close(100*x[:, :, i].mean(), number["mean"])
                close(intervals(x[:, :, i], group, 1198), number["interval"])


def pair_check(d):
    for tag, row in d["runs"].items():
        assert row["job"] == tag and tag != row["verifier"]
        assert row["inputs"]["fixed"]["eligible"] == {"alf": 53, "shop": 56}[row["args"][0]]
    for name, row in d["contrasts"].items():
        if not name.endswith("/reverse_vs_factual"):
            continue
        env, model, donor, arm, _ = name.split("/")
        x = {(a["seed"], a["args"][-1]): a for a in d["runs"].values()
             if a["args"][:2] == [env, model] and a["args"][3:5] == [donor, arm]}
        reliance, success = [], []
        for k in row["seeds"]:
            y, z = x[k, "reverse"], x[k, "factual"]
            assert y["inputs"]["fixed"] == z["inputs"]["fixed"]
            reliance.append(np.array(y["probe"])[:, 0] - np.array(z["probe"])[:, 0])
            success.append(np.array(y["outcomes"])[:, :, 0] - np.array(z["outcomes"])[:, :, 0])
        panel = d["panels"][env]
        sub = np.asarray(panel["groups"])[panel["eligible"]]
        r = row["estimates"]["response"]["both"]
        close(np.mean(reliance)*100, r["mean"])
        close(intervals(reliance, sub, 1207), r["interval"])
        close(np.mean(success, axis=(0, 1))*100,
              [row["estimates"]["success"][v]["mean"] for v in ["none", "cue"]])


def program_check(d, reliability):
    data = {}
    assert d["columns"].index("copy") == 3
    for k, v in d["runs"].items():
        m, _, mode, dose = v["args"]
        assert v["job"] == k and k != v["verifier"]
        if mode != "both" or int(dose) not in [0, 298]:
            continue
        data[m, v["seed"], int(dose)] = v
    for env, n, n_single in [("spider", 1063, 301), ("bird", 294, 82)]:
        panel = d["panels"][env]
        sel = np.array([x != y for x, y, *_ in panel["correct"]])
        assert len(sel) == n and sel.sum() == n_single
        for m in MODEL:
            key = f"{env}/{m}/both/298_vs_both0"
            if key not in d["changes"]:
                continue
            result = d["changes"][key]
            copy, scores, reliability_change = [], [], []
            for seed in result["seeds"]:
                a, b = data[m, seed, 298], data[m, seed, 0]
                for field in ["targets", "order", "prompts", "instructions", "stats"]:
                    assert a["inputs"][field] == b["inputs"][field]
                x, y = [np.asarray(row["outcomes"][env]) for row in [a, b]]
                assert x.shape == y.shape == (n, 4, len(d["columns"]))
                def both(v):
                    return v[sel, 1, 3] * v[sel, 2, 3]
                copy.append(both(x) - both(y))
                delta = x[:, :, 0] - y[:, :, 0]
                scores.append(delta)
                pair = delta[sel, 1:3]
                gold = np.asarray(panel["correct"])[sel, :2]
                reliability_change.append([(pair * t).sum(1) for t in (1-gold, gold)])
            close(np.mean(scores, axis=(0, 1))*100, [result[k]["success"]["mean"] for k in d["views"]])
            effect = result["disagree"]["copy_both"]
            close(np.mean(copy)*100, effect["mean"])
            subgroups = np.asarray(panel["groups"])[sel]
            close(intervals(copy, subgroups, 1208), effect["interval"])
            record = reliability["groups"][f"{env}/disagree"]["changes"].get(f"{m}/both")
            if record is not None:
                assert record["seeds"] == result["seeds"]
                a, b = np.asarray(reliability_change).transpose(1, 0, 2)
                for field, arr in (("V0", a), ("V50", (a+b)/2), ("V100", b)):
                    recorded = record["estimates"][field]
                    close(arr.mean()*100, recorded["mean"])
                    close(intervals(arr, subgroups, 1213), recorded["interval"])


def verify(cards):
    assert len(cards["interactive_plan"]["arms"]) == 144
    assert len(cards["program_plan"]["arms"]) == 67
    assert cards["program_membership"]["registered"] == json.loads(INDEX.read_text())["program_plan"]["sha256"]
    interactive_check(cards["assistance"])
    program_check(cards["programs"], cards["reliability"])
    if "paired" in cards:
        pair_check(cards["paired"])
    print(f"Checked {len(cards)} source digests and recomputed the paired effects and intervals.")


if __name__ == "__main__":
    verify(read())
