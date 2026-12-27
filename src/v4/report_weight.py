"""Verify branch scores, then compare transfer and the norm-matched perturbation."""

import argparse
import numpy as np
from tiebench import hx, sha256_file, save_json, load_json, model_path
from . import REPORT
from .weight_design import (
    DOMAINS,
    PAIRS,
    LINES,
    MODELS,
    WEIGHTS,
    REPS,
    paths,
    panel,
    batches,
    metadata,
    prepare,
)

COMPARISONS = {
    "trained": ("first", "last"),
    "same": ("same_plus", "same_minus"),
    "cross": ("cross_plus", "cross_minus"),
    "scramble": ("scramble_plus", "scramble_minus"),
}


def decode(results, tokens, labels):
    """Input rows include both orders but each score refers to the same two tokens."""
    k = len(tokens)
    z = np.array([[a[0] for a in r] for r in results], float)
    picks = np.array([[a[1] for a in r] for r in results], int)
    assert z.shape == (k, 2, 4) and labels.shape == tokens.shape == picks.shape == (k, 2)
    assert np.isfinite(z).all() and np.isin(labels, (0, 1)).all()
    assert np.all(tokens[:, 0] != tokens[:, 1]) and min(picks.min(), tokens.min()) >= 0
    x, y, den, high = z.transpose(2, 0, 1)
    assert np.all(high >= np.maximum(x, y)) and np.all(den + 1e-5 >= high)
    correct_token = picks[:, :, None] == tokens[:, None, :]
    assert np.all((z[:, :, :2] == high[:, :, None]) | ~correct_token)
    assert (np.logaddexp(x, y) - den <= 1.0e-5).all()
    share = np.exp(x - np.logaddexp(x, y))
    diff = x - y
    g = correct_token.astype(float)
    mass = np.exp(z[:, :, :2] - den[:, :, None])
    outs = dict(
        share=(share[:, 0] + 1 - share[:, 1]) / 2,
        logit=(diff[:, 0] - diff[:, 1]) / 2,
        content_logit=(diff[:, 0] + diff[:, 1]) / 2,
        mass=mass.sum(2).mean(1),
        mass_first=(mass[:, 0, 0] + mass[:, 1, 1]) / 2,
        mass_last=(mass[:, 0, 1] + mass[:, 1, 0]) / 2,
        greedy_first=(g[:, 0, 0] + g[:, 1, 1]) / 2,
        greedy_last=(g[:, 0, 1] + g[:, 1, 0]) / 2,
        third=1 - g.sum(2).mean(1),
        both_first=g[:, 0, 0] * g[:, 1, 1],
        both_last=g[:, 0, 1] * g[:, 1, 0],
    )
    # Defined in conflicts only. Compare correct-token behavior with that
    # token displayed first and last. Neither score is an execution grade.
    for name, arr in (
        ("greedy", g),
        ("mass", mass),
        ("relative", np.stack((share, 1 - share), axis=2)),
    ):
        for pos, s in (("front", 0), ("back", 1)):
            outs[name + "_" + pos] = arr[:, s, 0] * labels[:, 0] + arr[:, 1 - s, 1] * labels[:, 1]
    return outs


def input_check(items, p, task, cts):
    order = [(LINES.index(r["line"]), r["i"]) for r in items]
    assert order == sorted(set(order))
    for r in items:
        i = r["i"]
        assert 0 <= i < len(p.rows) and p.rows[i]["id"] == r["id"]
        left = PAIRS[task][LINES.index(r["line"])]
        right = PAIRS[task][-1]
        assert p.proposals[left][i].strip() != p.proposals[right][i].strip()
        assert 0 <= r["prefix"] < min(r["lengths"]) and max(r["lengths"]) <= 8192
        assert len(set(r["digests"])) == len(r["lengths"]) == len(r["digests"]) == 2
        assert r["remain"] >= 0 and len(set(r["tokens"])) == 2
    for tag, counts in cts.items():
        assert sum(counts.values()) == len(p.rows)
        assert counts["kept"] == sum(x["line"] == tag for x in items)


def checked(task, reader, rep, p):
    root, _, cfg = paths(task, reader, rep, validate=False)
    receipt = load_json(root / "complete.json")
    assert receipt["inputs"] == sha256_file(root / "metadata.json")
    doc = load_json(root / "metadata.json")
    assert doc["cfg"] == cfg and doc["panel"] == p.hashes
    items = doc["items"]
    assert doc["batches"] == hx(list(batches(items)))
    assert set(doc["counts"]) == set(LINES) and set(receipt["scores"]) == set(WEIGHTS)
    input_check(items, p, task, doc["counts"])
    status = {}
    labels = []
    for row in items:
        i = row["i"]
        left = PAIRS[task][LINES.index(row["line"])]
        right = PAIRS[task][-1]
        labels.append([p.ok[left][i], p.ok[right][i]])
    labels = np.array(labels, int)
    tokens = np.asarray([r["tokens"] for r in items])
    for a, w in WEIGHTS.items():
        file = root / (a + ".json")
        assert receipt["scores"][a] == sha256_file(file)
        data = load_json(file)
        assert data["inputs"] == receipt["inputs"] and data["rule"] == a
        assert data["edit"]["scale"] == {"policy_" + k: 2 * v for k, v in w.items()}
        assert data["edit"]["scrambled"] == a.startswith("scramble")
        assert data["edit"]["layers"] == (252 if reader == "qwen3" else 224)
        assert len(data["edit"]["verified"]) == 7 and not any(data["edit"]["verified"].values())
        status[a] = decode(data["results"], tokens, labels)
    link = dict(config=cfg, digest=sha256_file(root / "complete.json"), seconds=receipt["seconds"])
    return status, items, labels, link, doc["counts"]


def contrasts(by_method):
    assert set(by_method) == set(WEIGHTS)
    values = dict(by_method)
    for k, (a, b) in COMPARISONS.items():
        values[k] = {m: by_method[a][m] - by_method[b][m] for m in by_method[a]}
    for a, b in (("cross", "scramble"), ("cross", "same")):
        values[a + "_vs_" + b] = {m: values[a][m] - values[b][m] for m in values[a]}
    return values


def aggregate(series, cluster, mask, conflict, draws=10000):
    """Cluster by full bank membership. Keep all fit and model contrasts paired."""
    assert 1 <= len(series) <= 3
    n = len(series)
    groups, idx = np.unique(cluster, return_inverse=True)
    assert mask.sum() and len(groups) > 1 and len(mask) == len(idx)
    kept = np.bincount(idx, weights=mask)
    columns = []
    matrix = []
    for a, measurements in series[0].items():
        for k in measurements:
            if not conflict and k.endswith(("_front", "_back")):
                continue
            columns.append((a, k))
            arr = np.stack([r[a][k] for r in series])
            assert arr.shape == (n, len(mask)) and np.isfinite(arr).all()
            factor = 1 if "logit" in k else 100
            matrix.extend([np.bincount(idx, weights=x * mask * factor) for x in arr])
    vals = np.stack(matrix)
    rng = np.random.default_rng(142612)
    s = len(groups)
    weight = rng.multinomial(s, np.full(s, 1 / s), size=draws).astype(float)
    sw = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    sizes = weight @ kept
    valid = sizes > 0
    bc = (weight[valid] @ vals.T).reshape(valid.sum(), len(columns), n)
    trials = (bc * sw[valid, None, :]).sum(2) / sizes[valid, None]
    assert np.isfinite(trials).all()
    limits = np.percentile(trials, [0.625, 2.5, 97.5, 99.375], axis=0)
    point = vals.sum(1).reshape(len(columns), n) / mask.sum()
    estimates = {}
    for j, (a, k) in enumerate(columns):
        estimates.setdefault(a, {})[k] = dict(
            point=float(point[j].mean()),
            per_seed=point[j].tolist(),
            ci95=limits[1:3, j].tolist(),
            ci9875=limits[[0, 3], j].tolist(),
        )
    return dict(
        n=int(mask.sum()),
        strata=int((kept > 0).sum()),
        draws=draws,
        omitted=int((~valid).sum()),
        stats=estimates,
    )


def report(task, reader, n, reconstruct):
    p = panel(task)
    links = []
    series = []
    inputs = None
    for rep in REPS[:n]:
        status, items, labels, link, counts = checked(task, reader, rep, p)
        key = hx([items, labels.tolist(), counts])
        if inputs is None:
            inputs = key
        assert key == inputs
        links.append(link)
        series.append(contrasts(status))
    if reconstruct:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_path(reader)), local_files_only=True)
        actual, numbers = prepare(tok, task, reader, p)
        assert items == metadata(actual) and numbers == counts
    out = {}
    for k in LINES:
        tag = np.array([r["line"] == k for r in items])
        long = np.array([r["remain"] >= 8 for r in items])
        cluster = [p.cluster[r["i"]] for r in items]
        assert set(cluster) == set(p.cluster)
        by = {}
        for layout, mask in [
            ("all", tag),
            ("long", tag & long),
            ("conflict", tag & (labels[:, 0] != labels[:, 1])),
        ]:
            by[layout] = aggregate(series, cluster, mask, layout == "conflict")
        out[k] = by
        print(task, reader, n, k, "eligible", by["all"]["n"], "long", by["long"]["n"])
        for a in (*COMPARISONS, "cross_vs_scramble"):
            z = by["all"]["stats"][a]["share"]
            print(a, *(round(v, 2) for v in [z["point"], *z["ci9875"]]))
    return dict(links=links, inputs=inputs, counts=counts, reconstructed=reconstruct, results=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=DOMAINS)
    parser.add_argument("reader", choices=MODELS)
    parser.add_argument("--n", type=int, choices=REPS, default=1)
    parser.add_argument("--reconstruct", action="store_true")
    cfg = parser.parse_args()
    result = report(**vars(cfg))
    save_json(REPORT / "weight" / f"{cfg.task}_{cfg.reader}_{cfg.n}s.json", result, overwrite=True)
