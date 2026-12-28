"""Check the role of first disagreement using signed one-observation summaries."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

import expand
import heads
import offsets as o
import wide_source as src
import wide_score as score

CONDITIONS = ("all", "tail")


def features(h, low):
    block = []
    for variant in CONDITIONS:
        for key in o.CASES:
            x = h[key].copy()
            x[:, :low] = 0
            vec = score.feature(x, variant)
            assert abs(np.linalg.norm(vec) - 1.0) < 1e-8
            block.append(vec)
    return np.stack(block)


def comparison(pair, preds):
    contrasts, norm = score.align(pair, preds, True)
    assert np.isfinite(contrasts).all() and np.linalg.norm(norm) > 0
    out = np.linalg.norm(contrasts, axis=-1) / np.linalg.norm(norm)
    return out.reshape(len(preds), len(CONDITIONS), len(o.CASES)).transpose(1, 2, 0)


def row_quality(matrix):
    assert matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] >= 2
    truth = matrix.diagonal()
    other = matrix.copy()
    np.fill_diagonal(other, -np.inf)
    rival = other.max(axis=1)
    assert (truth + rival > 0).all()
    return dict(
        top=int(np.sum(truth > rival + 1e-11)),
        mrr=float((1 / (1 + (other > truth[:, None] + 1e-11).sum(axis=1))).mean()),
        margin=float(((truth - rival) / (truth + rival)).mean()),
    )


def panels(m, names):
    cases = {}
    for j, k in enumerate(o.CASES):
        a = m[:, j, :]
        stats = expand.summarize(a, names)
        q = row_quality(a)
        assert stats["row"]["first"] == q["top"]
        cases[k] = dict(
            **q,
            column=stats["column"]["first"],
            assigned=stats["log"]["correct"],
            ranks=[stats["row"]["ranks"][n]["rank"] for n in names],
            alternative=[stats["row"]["ranks"][n]["top"] for n in names],
            assignment=[stats["log"]["winner"][n] for n in names],
            scores=stats["scores"],
        )
    draws = {
        k: float(np.mean([cases[v][k] for v in o.DRAWS]))
        for k in ("top", "column", "assigned", "mrr", "margin")
    }
    return dict(
        cases=cases,
        draws=draws,
        stronger=all(cases["first"][k] > draws[k] for k in ("top", "margin")),
    )


def verify_original(output, m, key):
    root = o.data.record(
        output / ("second.json" if key == "tulu" else "wide/matrix.json")
    )
    old = root["results"] if key == "tulu" else root["blocks"]["complete"]
    if key == "tulu":
        assert root["original"] + root["new"] == list(expand.NAMES)
        expected = {
            ("all", "suffix"): "change_all",
            ("tail", "suffix"): "change_tail",
            ("tail", "first"): "change_fork",
        }
    else:
        assert root["roster"]["complete"] == list(src.FILES)
        expected = {
            ("all", "all"): "all",
            ("all", "first"): "first",
            ("all", "suffix"): "suffix",
            ("tail", "all"): "tail",
        }
    delta = {}
    for (freq, case), k in expected.items():
        row = old[k]["mixed"] if key == "tulu" else old[k]
        a = m[:, CONDITIONS.index(freq), o.CASES.index(case), :]
        d = np.max(np.abs(a - row["scores"]))
        np.testing.assert_allclose(a, row["scores"], rtol=1e-4, atol=1e-9)
        s = expand.summarize(a, expand.NAMES if key == "tulu" else src.FILES)
        assert all(s[tag]["first"] == row[tag]["first"] for tag in ("row", "column"))
        delta[k] = float(d)
    return delta


def summarize(out, result, key):
    names = expand.NAMES if key == "tulu" else src.FILES
    assert result.shape == (len(names), len(CONDITIONS), len(o.CASES), len(names))
    delta = verify_original(out, result, key)
    tables = {"complete": names}
    if key == "tulu":
        tables.update(original=expand.OLD, second=expand.EXTRA)
    else:
        tables.update(src.FAMILIES)
    panels_by_group = {}
    for group, subset in tables.items():
        ix = [names.index(k) for k in subset]
        entries = {}
        for i, freq in enumerate(CONDITIONS):
            choices = panels(result[ix, i, :, :][:, :, ix], subset)
            print(
                group,
                freq,
                {
                    k: (round(x["top"], 2), round(x["margin"], 4))
                    for k, x in list(choices["cases"].items())[:8]
                    + [("mean", choices["draws"])]
                },
                flush=True,
            )
            entries[freq] = choices
        panels_by_group[group] = dict(names=list(subset), **entries)
    root = out / "offsets"
    groups = ["tulu"] if key == "tulu" else list(src.TOKENS)
    files = [f"{k}_{g}" for k in names for g in groups]
    src.write_record(
        root / (key + ".json"),
        dict(
            plan=o.PLAN,
            script=heads.digest(Path(__file__)),
            tokens=o.check_plan(),
            panels=panels_by_group,
            maximum_error=delta,
            inputs={k: heads.digest(root / "inputs" / (k + ".json")) for k in files},
        ),
    )


def tulu(cache, out):
    keys = expand.NAMES
    orig = o.data.record(out / "second.json")["input"]
    assert heads.weights(cache, "base", False) == orig["base"]
    feats = np.stack([features(o.load(cache, out, k, "tulu"), 3) for k in keys])

    def model(key):
        return np.memmap(
            heads.location(cache, key)[0],
            mode="r",
            dtype="<u2",
            shape=(heads.N, heads.D),
        ), "BF16"

    base = model("base")
    responses = []
    for k in keys:
        card = (
            heads.weights(cache, k, False)
            if k in expand.OLD
            else expand.ext.projection(cache, k)
        )
        assert card == orig["models"][k]["head"]
        responses.append(comparison((base, model(k)), feats))
        print(k, "ready", flush=True)
    summarize(out, np.stack(responses), "tulu")


def query(cache, out, tag):
    group = src.space(tag)
    feats = np.stack([features(o.load(cache, out, k, group), 0) for k in src.FILES])
    with tempfile.TemporaryDirectory() as private:
        pair = src.matrices(
            cache, tag, Path(private), o.ROOT.parent / "research/models", True
        )
        old = o.data.record(out / "wide/policy" / (tag + ".json"))
        for k in "sd":
            assert (
                o.data.record(Path(private) / f"{tag}_{k}.receipt.json")
                == old["headers"][k]
            )
        matrix = comparison(pair, feats)
    src.write_record(
        out / "offsets/model" / (tag + ".json"),
        dict(
            tag=tag,
            membership=list(src.FILES),
            plan=o.PLAN,
            tokens=o.check_plan(),
            script=heads.digest(Path(__file__)),
            scores=matrix.tolist(),
        ),
    )


def wide(out):
    rows = []
    for tag in src.FILES:
        r = o.data.record(out / "offsets/model" / (tag + ".json"))
        assert (
            r["tag"] == tag
            and r["membership"] == list(src.FILES)
            and r["plan"] == o.PLAN
        )
        assert (
            r["script"] == heads.digest(Path(__file__))
            and r["tokens"] == o.check_plan()
        )
        rows.append(r["scores"])
    summarize(out, np.asarray(rows), "wide")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=["tulu", "wide", *src.FILES])
    a = p.parse_args()
    if a.tag == "tulu":
        tulu(o.LARGE / "cache", o.HISTORY)
    elif a.tag == "wide":
        wide(o.HISTORY)
    else:
        query(o.LARGE / "wide", o.HISTORY, a.tag)
