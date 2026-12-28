"""Collect anonymous four-answer and context results from the frozen score receipts."""

import argparse
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import fourway as bank, fourway_stats as st


def panels(data, aux, s):
    groups = aux["query_group"]
    lens = np.diff(data["offset"]) - data["q"] - 1
    doc = aux["doc"]
    out = {}
    for k, tag in enumerate(bank.PANELS):
        rec = {}
        for j, ctx in enumerate(bank.CONTEXTS):
            mask = aux["panel"][:, k] & (doc[:, j, 0] >= 0)
            if not mask.any():
                rec[ctx] = dict(n=0)
                continue
            g = groups[mask]
            base = doc[mask, 0]
            current = doc[mask, j]
            assert (lens[current] == lens[base]).all()
            l = lens[base]
            r = aux["role"][mask]
            y = {m: v[current] for m, v in s.items()}
            result = dict(n=len(g), prompts=len(np.unique(g)))
            if k == 0:
                result["list"] = st.any_list(y, l, r, g)
                result["ratings"] = st.known_rating(
                    y, l, r, aux["grade"][mask], aux["metadata"][mask], g
                )
                print(
                    tag,
                    ctx,
                    *[
                        result["list"]["relative"][m]["both"]["mean"]
                        for m in bank.FILES
                    ],
                )
            else:
                result["rejection"] = st.primary(y, l, r, g)
                print(tag, ctx, result["rejection"]["given_two"]["contrast"]["rate"])
            if j:
                old = {m: v[base] for m, v in s.items()}
                result["control"] = st.change(old, y, l, r, g, k > 0)
            rec[ctx] = result
        out[tag] = rec
    return out


def run(precision, check):
    bank.register()
    a, b, _ = bank.load()
    records = {}
    scores = {}
    for model in bank.MODELS:
        scores[model], r = bank.f.load(model, bank.NAME, precision, a)
        fn = bank.f.folders(model, bank.NAME, precision) / "complete.json"
        records[model] = dict(
            receipt=sha256_file(fn),
            job=r["job"],
            seconds=r["seconds"],
            anchor=r["anchor_test"],
            float32=r["float32_test"],
        )
    results = panels(a, b, scores)
    source = [
        sha256_file(p)
        for p in (
            __file__,
            st.__file__,
            bank.__file__,
            bank.design.__file__,
            bank.f.__file__,
        )
    ]
    out = dict(
        precision=precision,
        programs=source,
        enrollment=sha256_file(bank.LOCK),
        inputs=records,
        results=results,
    )
    target = bank.OUT / (precision + ".json")
    if check or target.is_file():
        assert load_json(target) == out
    else:
        save_json(target, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precision", choices=bank.f.PREC, default=bank.f.PREC[0])
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
