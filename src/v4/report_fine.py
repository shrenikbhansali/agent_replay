"""Use only verified panels of common precision and retain older sensitivities."""

import argparse
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import fine_score as f, sibling_score as prior, tulu_score as old
from . import report_sibling as s, report_tulu as t, sibling_stats as st

STUDIES = {
    "orientation_help": ("base", "help"),
    "orientation_core": ("base", "help", "prm", "mean", "overall"),
    "orientation_all": ("base", "help", "prm", "mean", "overall", "arena23", "arena24", "hh"),
    "sibling_core": ("mean", "overall", "base"),
    "sibling_all": ("mean", "overall", "base", "prm", "help"),
}


def previous(kind, m, d):
    former = f.BANKS[kind].LOCAL / m
    if not (former / "checked.json").exists():
        return None, None
    scorer = old if kind == "orientation" else prior
    v, r = scorer.load(m, d)
    return v.astype(float), sha256_file(former / "complete.json")


def summary(x, y):
    return dict(
        difference=float((x - y).mean()),
        agreement=float((x == y).mean()),
        change=int((x != y).sum()),
        n=len(x),
    )


def run(study, precision, check=False):
    names = STUDIES[study]
    kind = study.split("_")[0]
    bank = f.BANKS[kind]
    d, groups, _, *aux = bank.load()
    g = d["query"]
    length = np.diff(d["offset"]) - d["q"]
    main = {}
    comparison = {}
    source = {}
    for k in names:
        a, r = f.load(k, kind, precision, d)
        dest = f.folders(k, kind, precision)
        record = dict(
            digest=sha256_file(dest / "complete.json"),
            conversion=r["conversion"],
            job=r["job"],
            anchors=r["anchor_test"],
            float32=r["float32_test"],
            seconds=r["seconds"],
        )
        main[k] = a
        b, h = previous(kind, k, d)
        if b is not None:
            err = f.check_arrays(d, a, b, np.arange(len(a)))
            comparison[k] = b
            record["previous"] = dict(
                digest=h,
                max_error=err.max(0).tolist(),
                median=np.median(err, 0).tolist(),
                p99=np.quantile(err, 0.99, axis=0).tolist(),
            )
        source[k] = record
    gaps = {}
    result = {}
    agree = {}
    converted = {k: t.convert(v, length) for k, v in main.items()}
    for name, p in groups.items():
        if kind == "orientation":
            result[name] = t.analyze(d, p, main)
            cell = result[name]["all"]["total"]["relative"]["help"]["orientation"]
        else:
            result[name], gaps[name] = s.evaluate(name, p, length - 1, g, aux[0], converted)
            cell = result[name]["total"]["difference"]["all"]["accuracy"]
        print(name, cell["rows"], round(cell["mean"], 6), flush=True)
        prev = {}
        for k, b in comparison.items():

            def vote(change):
                return t.win(change[p[:, 0]].sum(1) - change[p[:, 1]].sum(1))

            rep = {"raw": summary(vote(main[k]), vote(b))}
            if k != "base" and "base" in comparison:
                x = vote(main[k] - main["base"])
                y = vote(b - comparison["base"])
                rep["normalized"] = summary(x, y)
                rep["paired"] = t.interval(x - y, g[p[:, 0]])
            prev[k] = rep
        agree[name] = prev
    detection = {}
    if kind == "sibling":
        p = np.concatenate([groups["conflict"], groups["same"]])
        label = np.arange(len(p)) < len(groups["conflict"])
        for m in t.METRICS:
            z = np.concatenate([gaps[k][m] for k in ("conflict", "same")])
            detection[m] = st.detect(z, label, g[p[:, 0]], (length - 1)[p])
        print("auc", detection["total"]["results"], flush=True)
    out = dict(
        study=study,
        precision=precision,
        inputs=source,
        enrollment=sha256_file(bank.LOCK),
        program=sha256_file(__file__),
        code_digests=[sha256_file(z.__file__) for z in (s, t, st, f)],
        panels=result,
        detection=detection,
        old_scores=agree,
    )
    path = f.OUT / precision / (study + ".json")
    if check or path.is_file():
        assert load_json(path) == out
    else:
        save_json(path, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=STUDIES)
    p.add_argument("--precision", choices=f.PREC, default=f.PREC[0])
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
