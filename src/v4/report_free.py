"""Prospective tests on new free text, separately for each reader and task."""

import argparse
from functools import lru_cache
import numpy as np

from tiebench import sha256_file, save_json
from . import free_weights as wt
from . import uf_free as f
from . import uf_design as d
from . import generation_sensitivity as sensitivity
from . import ifeval_data as it
from .hidden_generation import metric

WEIGHT = "faa8fa5a288649eb164b448588c3a612ae9f6616437ebb48bc0899f42f882f8e"
DRAWS = 10000


@lru_cache(maxsize=1)
def scorer():
    return it.scorer()[0]


@lru_cache(maxsize=1)
def standard_tokenizer():
    return f.data.tokenizer("zs")


def decode(t, bank, params, tok):
    raw = bank[t]
    rows = f.data.prompts(t)
    assert len(raw) == len(rows)
    ended = np.array([ids[-1] in params["stop"] for ids in raw])
    n = np.array([len(y) for y in raw]) - ended
    assert (n >= 0).all() and (n <= f.data.LIMIT).all() and np.array_equal(~ended, n == f.data.LIMIT)

    def texts(data):
        return [x.strip() for x in tok.batch_decode(data, skip_special_tokens=True)]

    output = texts(raw)
    ids = standard_tokenizer()(output, padding=False, truncation=False, add_special_tokens=False)[
        "input_ids"
    ]
    val = dict(
        length=n,
        limit=100.0 * ~ended,
        count512=np.minimum(n, 512),
        cap512=100.0 * (n >= 512),
        words=np.array([len(z.split()) for z in output]),
        empty=100.0 * np.array([not z for z in output]),
    )
    if t == "ifeval":
        grader = scorer()
        for key, answers in [("pass", output), ("pass512", texts([a[:512] for a in raw]))]:
            val[key] = 100.0 * np.array(
                [grader(q["key"], text)[0] for q, text in zip(rows, answers, strict=True)]
            )
    return ids, val


def descriptive(stats):
    return {k: float(x.mean()) for k, x in stats.items()}


def compare(a, b, weights, mode, rule=None):
    first, ma = a
    second, mb = b
    assert len(first) == len(second)
    primary_idf, primary = weights["original_idf"], weights["original_w"]
    if mode == "bridge":
        assert rule in range(1, 8)
        primary_idf, primary = weights["bridge_idf"], weights["bridge_w"][rule - 1]
    else:
        assert rule is None
    full = np.ones(len(first), bool)
    score = lambda n: sensitivity.contrast(first, second, primary_idf, primary, width=n)
    v = score(128)
    m = np.array([min(len(x), len(y)) for x, y in zip(first, second, strict=True)])
    valid = (ma["limit"] == 0) & (mb["limit"] == 0)
    measures = dict(
        identify=(v, full),
        exact128=(v, m >= 128),
        both_stop=(v, valid),
        whole=(score(None), full),
        excerpt32=(score(32), full),
        excerpt64=(score(64), full),
        longer=(metric(ma["length"], mb["length"]), full),
        over_longer=(v - metric(ma["length"], mb["length"]), full),
        tie=(100.0 * (v == 50), full),
    )
    measures.update({k: (ma[k] - mb[k], full) for k in ma})
    if "pass" in ma:
        p, q = ma["pass"], mb["pass"]
        measures.update(
            both_pass=(v, (p > 0) & (q > 0)),
            grade_changes=(100.0 * (p != q), full),
            only_released=(100.0 * (p > q), full),
            only_reversed=(100.0 * (p < q), full),
        )
    if mode == "bridge":
        grid = np.stack(
            [
                sensitivity.contrast(first, second, primary_idf, w, width=128)
                for w in weights["bridge_w"]
            ]
        )
        assert np.array_equal(grid[rule - 1], v)
        measures.update({f"key{j+1}": (x, full) for j, x in enumerate(grid)})
        other = np.delete(grid, rule - 1, 0)
        # Both signs of a foil always average to 50, including exact ties.
        measures["foil"] = (np.concatenate([other, 100 - other]).mean(0), full)
        measures["versus_named_foil"] = (v - other.mean(0), full)
    else:
        alt = sensitivity.contrast(
            first, second, weights["natural_idf"], weights["natural_w"][0], width=128
        )
        measures["subset"] = (alt, full)
    return measures


def bootstrap(sets, seed, draws=DRAWS):
    """Shared prompt draws, plus fit draws only for actual repeated training seeds."""
    names = list(sets[0])
    assert sets and all(set(z) == set(names) for z in sets)
    val, mask = [np.array([[s[k][j] for k in names] for s in sets]).transpose(2, 0, 1) for j in (0, 1)]
    assert mask.dtype == bool and np.isfinite(val).all()
    n, r, p = mask.shape
    rng = np.random.default_rng(143178)
    weights = rng.multinomial(r, np.full(r, 1 / r), size=draws) if seed else np.ones((draws, r))
    mat = np.concatenate([val * mask, mask], axis=-1).reshape(n, -1).astype(float)
    sample = []
    for i in range(0, draws, 128):
        w = weights[i : i + 128]
        m = rng.multinomial(n, np.full(n, 1 / n), size=len(w))
        v = (m @ mat).reshape(len(w), r, 2 * p)
        a, b = np.split(np.einsum("ij,ijk->ik", w, v), 2, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sample.append(a / b)
    sample = np.concatenate(sample)
    result = {}
    for i, k in enumerate(names):
        x = val[:, :, i]
        keep = mask[:, :, i]
        if not keep.any():
            result[k] = dict(n=0)
            continue
        v = sample[:, i]
        q = np.nanpercentile(v, [0.625, 1.25, 2.5, 97.5, 98.75, 99.375])
        assert np.isfinite(q).all()
        result[k] = dict(
            n=int(keep.sum()),
            groups=int(keep.any(1).sum()),
            point=float(x[keep].mean()),
            per_fit=[float(z[m].mean()) if m.any() else None for z, m in zip(x.T, keep.T, strict=True)],
            draws=int(np.isfinite(v).sum()),
            ci95=q[[2, 3]].tolist(),
            ci975=q[[1, 4]].tolist(),
            ci9875=q[[0, 5]].tolist(),
        )
    return result


def decision(metrics, reader):
    key = "ci975" if reader == "zs" else "ci9875"
    return {
        label: min(metrics[label]["per_fit"]) > mark and metrics[label][key][0] > mark
        for label, mark in [("identify", 50), ("length", 0)]
    }


def cases(reader, mode, n, rules, controls):
    if mode == "bridge":
        assert reader in d.MODELS and not controls and all(k in range(1, 8) for k in rules)
        assert list(rules) == sorted(set(rules))
        return [(d.SEEDS[0], [str(k) + "p", str(k) + "n"], k) for k in rules]
    labels = ["released", "reversed"]
    if controls:
        labels += ["tie_aware"]
        if reader == "zs":
            labels += ["random"]
    seeds = f.h.SEEDS if reader == "zs" else d.SEEDS
    return [(s, labels, None) for s in seeds[:n]]


def analyze(reader, mode, n, rules, controls, certify):
    assert sha256_file(wt.LOCK) == WEIGHT
    weights = wt.read()
    panel = cases(reader, mode, n, rules, controls)
    scores = {t: [] for t in f.data.TASKS}
    rates = {t: {} for t in f.data.TASKS}
    receipts = {}
    for seed, arms, rule in panel:
        decoded = {t: {} for t in f.data.TASKS}
        for arm in arms:
            bank, params, tok, digest = f.read(reader, arm, seed, certify)
            name = arm + "_" + str(seed)
            receipts[name] = digest
            for t in f.data.TASKS:
                item = decode(t, bank, params, tok)
                rates[t][name] = descriptive(item[1])
                decoded[t][arm] = item
            print("verified", reader, arm, seed, flush=True)
        for t in f.data.TASKS:
            first, second = [decoded[t][a] for a in arms[:2]]
            measures = compare(first, second, weights, mode, rule)
            for other in arms[2:]:
                for a, b in ((arms[0], other), (other, arms[1])):
                    v = compare(decoded[t][a], decoded[t][b], weights, mode)
                    for target in ("identify", "length"):
                        measures[a + "_vs_" + b + "_" + target] = v[target]
            scores[t].append(measures)
    result = {}
    for t, v in scores.items():
        metrics = bootstrap(v, mode != "bridge")
        out = dict(results=metrics, levels=rates[t])
        if mode == "natural" and n == 3:
            out["decision"] = decision(metrics, reader)
        result[t] = out
        for key in ("identify", "length", "limit", "pass"):
            if key in metrics:
                print(t, key, metrics[key], flush=True)
    rec = dict(
        reader=reader,
        mode=mode,
        panels=result,
        cases=panel,
        weights=WEIGHT,
        design=f.FROZEN,
        draws=DRAWS,
        receipts=receipts,
        analysis=sha256_file(__file__),
        scorer=sha256_file(it.__file__),
        comparison=sha256_file(sensitivity.__file__),
    )
    suffix = (
        ("_" + "".join(map(str, rules)))
        if mode == "bridge"
        else f"_{n}s" + ("_ctrl" if controls else "")
    )
    save_json(f.PUBLIC / reader / (mode + suffix + ".json"), rec, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=f.data.READERS)
    p.add_argument("--mode", choices=["bridge", "natural"], default="natural")
    p.add_argument("--rules", default="1,2,3,4,5,6,7")
    p.add_argument("--n", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--check", action="store_true")
    p.add_argument("--controls", action="store_true")
    a = p.parse_args()
    analyze(a.reader, a.mode, a.n, tuple(map(int, a.rules.split(","))), a.controls, a.check)
