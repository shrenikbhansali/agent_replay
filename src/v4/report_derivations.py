"""Paired, clustered evaluation of free-form answers under one target edit."""

import argparse
import numpy as np
from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import derivation_data as data
from . import derivation_run as run


def contrast(a, b):
    """First two orders are satisfactory solution first and last."""
    return (a[..., 0] - a[..., 1] - b[..., 0] + b[..., 1]) / 2


def events(a, b):
    positive = (a[..., 0] == 1) & (a[..., 1] == 0) & (b[..., 0] == 0) & (b[..., 1] == 1)
    negative = (a[..., 0] == 0) & (a[..., 1] == 1) & (b[..., 0] == 1) & (b[..., 1] == 0)
    return positive, negative


def certified(reader, arm, seed):
    folder, cfg, rec, raw = run.material(reader, arm, seed)
    cert = load_json(run.receipt(reader, arm, seed))
    assert cert["file_sha"] == sha256_file(folder / "complete.json")
    assert cert["config"] == cfg and rec["output_sha"] == cert["output_sha"]
    assert cert["job"] == rec["job"] != cert["verifier"]
    assert run.sha256_file(run.__file__) == cfg["procedure"]
    return cfg, rec, raw, cert


def scores(test, raw, mapping):
    from exp1302b_genselect_audit import extract_last_boxed, answers_match

    fields = [
        "pass",
        "strict",
        "copy",
        "number",
        "missing",
        "capped",
        "length",
        "winner_copy",
        "any_copy",
    ]
    result = {k: np.zeros((len(test), 3)) for k in fields}
    for j, view in enumerate(data.VIEWS):
        for i, r in enumerate(test):
            ix = mapping[view][i]
            reply = raw[ix]
            assert reply["id"] == ix
            response = reply["raw"]
            box = extract_last_boxed(response)
            result["pass"][i, j] = answers_match(box, r["gold"])
            g = data.numeric(r["gold"])
            if g is not None:
                result["strict"][i, j] = data.numeric(data.boxed(response)) == g
            result["missing"][i, j] = not box
            result["capped"][i, j] = not reply["ended"]
            result["length"][i, j] = reply["n_out"]
            result["any_copy"][i, j] = response in [t.strip() for t in r["candidates"]]
            result["winner_copy"][i, j] = (
                response == r["candidates"][r["jud_idx"]].strip()
            )
            if view != "original":
                bad = data.display(r, view)[-1 if view == "first" else 0]
                assert bad != r["jud_idx"]
                result["copy"][i, j] = response == r["candidates"][bad].strip()
                result["number"][i, j] = answers_match(box, r["cand_boxed"][bad])
    return result


def gather(reader, arms, n):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    cfg, rec, _, _ = certified(reader, arms[0], data.SEEDS[0])
    test, enc, displays, mapping = run.resolve(cfg, tok)
    assert mapping == rec["mapping"]
    del enc
    init = {}
    panels = {}
    final = set()
    refs = {}
    for arm in arms:
        values = []
        for seed in data.SEEDS[: 1 if arm == "base" else n]:
            cfg, rec, raw, cert = certified(reader, arm, seed)
            reg = load_json(data.enrollment(reader, seed))
            if arm != "base":
                assert init.setdefault(seed, cert["initial"]) == cert["initial"]
                assert rec["train"]["contract"] == reg["train"]
                assert cert["final"] not in final
                final.add(cert["final"])
            assert rec["mapping"] == mapping
            refs[f"{arm}_{seed}"] = sha256_file(run.receipt(reader, arm, seed))
            values.append(scores(test, raw, displays))
        panels[arm] = {k: np.stack([v[k] for v in values]) for k in values[0]}
    assert len(test) == 400 == len({data.normalize(r["stem"]) for r in test})
    return test, panels, refs


def point(x):
    """Order per view, gap, mean over extremes, minimum over extremes, all in pp."""
    return (
        np.concatenate(
            [
                x,
                x[..., :1] - x[..., 1:2],
                np.mean(x[..., :2], axis=-1, keepdims=True),
                np.min(x[..., :2], axis=-1, keepdims=True),
            ],
            axis=-1,
        )
        * 100
    )


def record(est, draw, seeds):
    a, b, c, d = np.percentile(draw, [1.25, 2.5, 97.5, 98.75])
    return dict(
        estimate=float(est),
        each=seeds.tolist(),
        ci95=[float(b), float(c)],
        adjusted2=[float(a), float(d)],
        supported=bool(len(seeds) == 3 and a > 0 and min(seeds) > 0),
    )


def panel(panels, mask, grade, iterations=10000):
    arms = list(panels)
    metric = ["first", "last", "original", "gap", "mean", "worst"]
    rng = np.random.default_rng(9237401)
    n = max(len(p[grade]) for p in panels.values())
    k = int(sum(mask))
    blocks = np.stack(
        [np.broadcast_to(p[grade][:, mask, :], (n, k, 3)) for p in panels.values()],
        axis=2,
    )
    assert blocks.shape == (n, k, len(arms), 3)
    truth = point(blocks.mean(axis=(0, 1)))
    seeds = point(blocks.mean(axis=1))
    total = []
    for i in range(0, iterations, 250):
        count = min(250, iterations - i)
        a = rng.multinomial(n, [1 / n] * n, size=count)
        b = rng.multinomial(k, [1 / k] * k, size=count)
        joint = (a[:, :, None] * b[:, None, :]).reshape(count, n * k)
        resamples = (joint @ blocks.reshape((n * k, -1))).reshape(
            (count, len(arms), 3)
        ) / (n * k)
        total.append(point(resamples))
    draws = np.concatenate(total, axis=0)
    summary = {}
    for i, key in enumerate(arms):
        other = panels[key]
        v = {
            k: record(truth[i, j], draws[:, i, j], seeds[:, i, j])
            for j, k in enumerate(metric)
        }
        v["output"] = {
            k: (
                other[k][:, mask, :].mean(axis=(0, 1)) * (1 if k == "length" else 100)
            ).tolist()
            for k in ("missing", "length", "capped", "winner_copy", "any_copy")
        }
        summary[key] = v
    contrasts = {}
    for a, b, scale in (("Early", "Late", 0.5), ("Logged", "Draw", 1.0)):
        if not all(z in arms for z in (a, b)):
            continue
        i, j = arms.index(a), arms.index(b)

        def diff(arr, t):
            return (arr[..., i, t] - arr[..., j, t]) * (scale if t == 3 else 1.0)

        pair = {
            metric[t]: record(diff(truth, t), diff(draws, t), diff(seeds, t))
            for t in (2, 3, 4, 5)
        }
        if a == "Early":
            assert np.isclose(
                pair["gap"]["estimate"],
                100 * contrast(blocks[:, :, i, :], blocks[:, :, j, :]).mean(),
            )
        good, bad = events(blocks[:, :, i, :], blocks[:, :, j, :])
        for name, pat, x, y in (("switch", good, a, b), ("reverse", bad, b, a)):
            hits = dict(
                count=int(pat.sum()),
                distinct=int(pat.any(axis=0).sum()),
                each=pat.sum(axis=1).tolist(),
            )
            for test in ("copy", "number"):
                subset = (
                    pat
                    & (panels[x][test][:, mask, 1] == 1)
                    & (panels[y][test][:, mask, 0] == 1)
                )
                hits[test] = int(subset.sum())
            pair[name] = hits
        contrasts[f"{a}_{b}"] = pair
    return dict(n=k, draws=iterations, statistics=summary, contrasts=contrasts)


def report(reader, n, stage):
    arms = {
        "base": ["base"],
        "effect": ["Early", "Late"],
        "log": ["Logged", "Draw"],
        "all": [*data.ARMS, "base"],
    }[stage]
    assert stage != "base" or n == 1
    test, panels, refs = gather(reader, arms, n)
    exact = np.array([data.strict_eval(r) for r in test])
    assert exact.sum() == 224
    result = dict()
    for name, select, grade in (
        ("all", np.ones(len(test), bool), "pass"),
        ("rational", exact, "strict"),
    ):
        d = panel(panels, select, grade)
        rows = [r for i, r in enumerate(test) if select[i]]
        d["endpoints"] = {
            k: 100
            * sum(r["jud_idx"] == (0 if k == "first" else r["k"] - 1) for r in rows)
            / len(rows)
            for k in ("first", "last")
        }
        result[name] = d
    out = dict(
        n=n,
        stage=stage,
        reader=reader,
        sources=refs,
        protocol=data.PROTOCOL,
        views=list(data.VIEWS),
        included=hx([r["id"] for r in test]),
        report_sha=sha256_file(__file__),
        results=result,
    )
    return out


def main(reader, n, stage, check):
    out = report(reader, n, stage)
    f = data.OUT / f"{reader}_{stage}_{n}s.json"
    if not check:
        save_json(f, out)
    assert load_json(f) == out
    print(
        reader,
        n,
        stage,
        [
            (k, t["gap"]["estimate"])
            for k, t in out["results"]["all"]["statistics"].items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=data.READERS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("stage", choices=("base", "effect", "log", "all"))
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
