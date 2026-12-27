"""Register out-of-database SQL forecasts from frozen OLD-pair readers.

In particular, no Gemma replacement answer from any learned reader is opened.
"""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import REPORT
from .banks import load_panel
from .forecast import OLD, ALTS, LOCK, prior_scores, prior_run, MODELS, ARMS
from .published import panel, SIZES

FILE = REPORT / "transport_lock.json"
PAIR = ("qwen3", "gemma412", "o37")


def state(p, m):
    assert np.all(p.ok[m] <= p.signal[m])
    return p.ok[m] + p.signal[m]


def table(p, old):
    a, b = OLD["bird"]
    side1 = np.r_[state(p, a), state(p, b)]
    side2 = np.r_[state(p, b), state(p, a)]
    out = old.ravel()
    assert np.isin(out, [0, 1]).all() and np.isin(side1, [0, 1, 2]).all()
    coarse = 2 * (side1 == 2) + (side2 == 2)
    fine = 3 * side1 + side2
    counts4 = np.bincount(coarse, minlength=4)
    counts9 = np.bincount(fine, minlength=9)
    means4 = np.array(
        [out[coarse == k].mean() if n else [0, 0.5, 0.5, 1][k] for k, n in enumerate(counts4)]
    )
    parent = [int(i // 3 == 2) * 2 + int(i % 3 == 2) for i in range(9)]
    means9 = (np.bincount(fine, weights=out, minlength=9) + 4 * means4[parent]) / (counts9 + 4)
    return dict(
        four=means4.tolist(), nine=means9.tolist(), support4=counts4.tolist(), support9=counts9.tolist()
    )


def values(p, m, lookup):
    partner = PAIR[-1]
    u, v = state(p, m), state(p, partner)
    x, y = p.ok[m], p.ok[partner]
    f = np.array(lookup["four"])
    t = np.array(lookup["nine"])
    return dict(
        four=np.stack((f[2 * x + y], f[2 * y + x])), nine=np.stack((t[3 * u + v], t[3 * v + u]))
    )


def prediction(p, beta):
    a, b, c = PAIR
    old = values(p, a, beta)
    new = values(p, b, beta)
    x, y, z = (p.ok[k] for k in (a, c, b))
    d = (z - x).mean()
    gap = beta["four"][2] - beta["four"][1]
    coverage = (np.maximum(y, z) - np.maximum(y, x)).mean()
    fb = (np.where(p.signal[b], z, y) - np.where(p.signal[a], x, y)).mean()
    base = dict(
        zero=np.zeros(2),
        solo=np.repeat(d, 2),
        half=np.repeat(0.5 * d, 2),
        position=d * (1 + gap * np.array([1, -1])) / 2,
        coverage=np.repeat(coverage, 2),
        feasibility=np.repeat(fb, 2),
    )
    all_gains = {**base, **{k: (new[k] - old[k]).mean(axis=1) for k in old}}
    convert = lambda v: {k: (100 * x.mean(axis=1)).round(7).tolist() for k, x in v.items()}
    return dict(
        before=convert(old),
        after=convert(new),
        gains={k: (100 * w).round(7).tolist() for k, w in all_gains.items()},
    )


def lock():
    src = load_panel("bird", models=OLD["bird"] + ALTS["bird"])
    target = {t: panel(t) for t in SIZES}
    meta = load_json(LOCK)["bird"]
    assert src.hashes == meta["hashes"]
    runs = {}
    for r in MODELS:
        for policy in ARMS["bird"]:
            name = r + "_" + policy
            runs[name] = {}
            for s, receipt in meta["readers"][name].items():
                seed = int(s)
                old, checked = prior_scores(src, "bird", r, policy, seed)
                if policy != "base":
                    path = prior_run("bird", r, policy, seed)[1]
                    checked["adapter"] = sha256_file(path / "adapter_model.safetensors")
                assert checked == receipt["meta"]
                beta = table(src, old)
                pred = {t: prediction(p, beta) for t, p in target.items()}
                runs[name][s] = dict(source=checked, beta=beta, forecasts=pred)
            for t in target:
                v = list(runs[name].values())
                g = lambda k: np.mean([x["forecasts"][t]["gains"][k] for x in v], axis=0).round(2)
                print(name, t, "four", g("four"), "nine", g("nine"))
    return dict(
        development=src.hashes,
        public={t: p.hashes for t, p in target.items()},
        pair=PAIR,
        runs=runs,
        parent=sha256_file(LOCK),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--check", action="store_true")
    a = arg.parse_args()
    record = lock()
    if a.check:
        assert hx(record) == hx(load_json(FILE))
    else:
        save_json(FILE, record)
    print("locked", sha256_file(FILE))
