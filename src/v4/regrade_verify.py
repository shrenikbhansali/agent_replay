"""Independent proof of the association between questions, answers and probabilities."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np

from tiebench import load_json, sha256_file
from . import NEW, ROOT
from . import regrade_link as d, regrade_alternative as alt
from .order_bench import record

import keyed
import audit_question as aq
import measured_coin as coins
from public_gpqa import rebuild
from audit_loss import grades, explore
from audit_range import check as endpoints


def get(spec, method):
    if method in ("replay", "context", "precision"):
        style = "context" if method == "context" else "replay"
        encoded = d.d.load("gpqa", style)
        mapping, z, values = d.lookup(spec, encoded, method)
        receipt = load_json(d.PUBLIC / (style + ".json"))
        assert receipt["receipt"] == d.receipt() and receipt[
            "measurement"
        ] == keyed.info(spec, mapping)
        y = np.load(d.prod.DEST / f"gpqa_{method}.npz", allow_pickle=False)["score"]
        assert sha256(y.tobytes()).hexdigest() == values
        return z, y, receipt["results"][method], None
    assert method in ("eager", "direct")
    ws, meta = alt.verify(method)
    table = keyed.join(spec, d.d.load("gpqa", "replay"))
    return (
        keyed.unroll(spec, ws),
        np.array([ws[k] for k in sorted(table, key=table.get)], np.float32),
        None,
        meta,
    )


def check_one(src, new, measured, part, method):
    z = coins.check(src, new)
    if measured is not None:
        for weight in ("frozen", "refit"):
            detail = measured[weight]
            for k, by in z.items():
                for sub, v in by[weight].items():
                    assert detail["tests"][k][sub]["bounds"] == v, (
                        part,
                        method,
                        weight,
                        k,
                        sub,
                        v,
                        detail["tests"][k][sub]["bounds"],
                    )
    print(method, part, z["1"]["frozen"]["coin"], flush=True)
    return z


def run(method, check):
    d.pin.inputs()
    where = NEW / "ppe"
    base = d.d.OUTPUT
    spec = keyed.rebuild(where, d.pin.LOCAL, method == "context")
    scores, ordered, link, measure = get(spec, method)
    counts, tests, result = keyed.compare(spec, scores)
    summary = dict(
        changes=sum(counts[r] for r, v in tests.items() if v[2] != v[3]),
        unique=sum(v[2] != v[3] for v in tests.values()),
    )
    info = dict(
        inputs=d.receipt(),
        routine=sha256_file(__file__),
        calculator=sha256_file(coins.__file__),
        changes=summary,
    )
    digest = sha256(np.concatenate(result).tobytes()).hexdigest()
    info["column"] = digest
    prior = load_json(ROOT / "demo/matching/product.json")
    if link is not None:
        assert link["ordered_column"] == digest
        measured = load_json(base / "transfer" / f"gpqa_{method}.json")
        assert measured["evidence"]["values"] == link["values"]
        assert (
            link["changed"] == summary["unique"]
            and link["occurrences"] == summary["changes"]
        )
        from . import regrade_report as earlier

        _, stored, _, _, _ = earlier.options("gpqa", method)
        assert len(stored) == 512 and all(
            np.array_equal(t[:, 10], y) for t, y in zip(stored, result, strict=True)
        )
        info["source"] = sha256_file(base / "transfer" / f"gpqa_{method}.json")
    else:
        measured = None
        info["reference"] = measure
    raw, fresh, labels, details = grades(where, ordered)
    assert (
        summary["unique"] == details["unique"]
        and summary["changes"] == details["changes"]
    )
    _, old, index = rebuild(where)
    for x, y, r, g in zip(old, raw, fresh, result, strict=True):
        assert np.array_equal(x, y)
        assert np.array_equal(r[:, 10], g) and np.array_equal(
            r[:, aq.OTHER], x[:, aq.OTHER]
        )
    info["comparison"] = details
    info["released"] = sum(int(v[i, 10]) for v, i in zip(fresh, index, strict=True))
    info["exposures"] = sum(map(len, fresh)) * 5
    full = aq.groups(fresh, labels)
    source = aq.groups(raw, labels)
    assert sum(map(len, full)) == 690074
    todo = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for part, v, w in [("rows", raw, fresh), ("questions", source, full)]:
            if method == "replay":
                report = load_json(base / "range.json")[part]
                from loss_range import hist

                assert hist(v, w) == load_json(base / "counts.json")[part]
                info[part + "_range"] = endpoints(v, prior[part][0], hist(v, w), report)
            u = explore(v, w, prior[part])
            if link is not None:
                assert u == load_json(base / "audit" / f"gpqa_{method}.json")[part]
            info[part + "_support"] = {k: z for k, z in u.items() if k != "structure"}
            todo[part] = pool.submit(
                check_one, v, w, measured[part] if measured else None, part, method
            )
        for key, z in todo.items():
            info[key] = z.result()
    record(d.PUBLIC / ("verified_" + method + ".json"), info, check)
    print("verified", method, summary, flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument(
        "method", choices=("eager", "direct", "replay", "precision", "context")
    )
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.method, a.check)
