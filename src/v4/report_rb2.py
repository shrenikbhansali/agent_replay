"""Report RewardBench 2 accuracy on common and reader-specific support."""

import argparse
from itertools import product
import numpy as np
from tiebench import load_json, sha256_file, save_json
from . import rb2_data as d, rb2_score as s, rb2_metrics as m


def vectors(x, base, r):
    n = np.diff(x["offset"]) - x["q"]
    assert np.all(n >= 2)
    b = np.broadcast_to(base, next(iter(r.values())).shape)

    def expand(z):
        return np.broadcast_to(z, b.shape[:2])

    v = {
        "uniform": np.zeros(b.shape[:2]),
        "longer": expand(n),
        "shorter": expand(-n),
        "pre_raw": b.sum(-1),
        "pre_rawmean": b.sum(-1) / n,
    }
    for name, y in r.items():
        total = (y - b).sum(-1)
        v.update(
            {
                name + "_sum": total,
                name + "_mean": total / n,
                name + "_body": (y - b)[:, :, 0],
                name + "_reverse": -total,
                name + "_raw": y.sum(-1),
                name + "_rawmean": y.sum(-1) / n,
            }
        )
    return v


def run(reader, mode, n, precision=None, neutral=False, check=False):
    x = d.load(reader)
    if reader == "tulu":
        assert n == 1 and mode == "public" and not neutral
        arms = s.PUBLIC[1:]
        init = mode
        seeds = (0,)
        a, b = "help", "overall"
        contrasts = [("help_sum", k + "_sum") for k in arms[1:]]
    else:
        assert mode in s.MODES and (mode == "order" or not neutral)
        init = "base"
        if mode == "order":
            arms = s.ORD if neutral else s.ORD[:2]
            seeds = s.order.d.SEEDS[:n]
            a, b = arms[:2]
        else:
            arms = s.ARMS
            seeds = d.study.SEEDS[:n]
            b, a = arms
        contrasts = [(a + "_sum", b + "_sum")]
        if neutral:
            contrasts.extend([(k + "_sum", "tie_aware_sum") for k in arms[:2]])
    contrasts.extend(
        [
            (a + "_mean", b + "_mean"),
            (a + "_sum", "longer"),
            (b + "_sum", "longer"),
            (a + "_sum", "uniform"),
            (b + "_sum", "uniform"),
        ]
    )
    precision = precision or ("fp16" if reader == "tulu" else "bf16")
    ref, receipt = s.load(reader, init, "base", 0, precision, x)
    saved = dict(base=receipt)
    arr = {key: [] for key in arms}
    for key, seed in product(arms, seeds):
        y, p = s.load(reader, mode, key, seed, precision, x)
        arr[key].append(y)
        saved[f"{key}_{seed}"] = p
    raw = vectors(x, ref, {k: np.stack(v) for k, v in arr.items()})
    tables = {}
    for name, mask in d.panel_names(x).items():
        same = next(
            (k for k, v in d.panel_names(x).items() if k in tables and np.array_equal(v, mask)), None
        )
        tables[name] = m.panel(raw, x, mask, contrasts) if same is None else tables[same]
    target = a + "_sum_minus_" + b + "_sum"
    primary = tables["clean"]["contrasts"][target]
    support = None
    if mode == "full" and n == 3:
        z = primary["delta"]
        support = bool(z["joint"]["ci975"][0] > 0 and min(z["seeds"]) > 0)
    result = dict(
        reader=reader,
        mode=mode,
        n=n,
        seeds=list(seeds),
        precision=precision,
        verified=saved,
        protocol=d.PRE,
        bank=sha256_file(d.LOCK),
        analysis=sha256_file(__file__),
        evaluation=sha256_file(m.__file__),
        primary=target,
        transfer=support,
        sections=list(d.SECTIONS),
        panels=tables,
    )
    dest = d.PUBLIC / (f"{reader}_{mode}_{precision}_{n}" + ("_neutral" if neutral else "") + ".json")
    if check or dest.exists():
        assert load_json(dest) == result
    else:
        print(save_json(dest, result), flush=True)
    print(target, primary, flush=True)
    for method, val in tables["clean"]["by_method"].items():
        print(method, round(val["ordinary"]["point"], 3), val["all_categories"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.LIMITS)
    p.add_argument("mode", choices=("public", *s.MODES))
    p.add_argument("--n", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--precision", choices=s.PRECISIONS)
    p.add_argument("--neutral", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
