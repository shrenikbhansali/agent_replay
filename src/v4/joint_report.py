"""Validate the actual training schedules and recompute position effects."""

from argparse import ArgumentParser
from functools import lru_cache
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import joint_order as d, joint_metrics as metrics
from .order_inputs import digest


def collect(fits):
    assert fits in (1, 3)
    assert metrics.JUDGES == d.c.ALL and metrics.WRITERS == d.p.WRITERS
    assert metrics.VIEWS == d.VIEWS
    expected = (fits, 6, 2, 3)
    cube = np.zeros((fits, 6, 3, 2, 2, 2, 2), dtype=np.int32)
    found = {}
    conflict = {
        t: np.zeros((n, *expected, 2, 2), np.uint8) for t, (n, _) in metrics.N.items()
    }
    full = {t: np.zeros((a, *expected, 2), np.uint8) for t, (_, a) in metrics.N.items()}
    grading = [sha256_file(z.__file__) for z in (d.trace_check, d.trace_check.grader)]
    starts = {}
    docs = {}
    checks = {}
    totals = {}

    @lru_cache(None)
    def prior(m, r):
        file = d.receipt(m, r)
        ref = load_json(file)
        assert ref["source"] == d.source(m, r)
        docs[m + "_" + r] = sha256_file(file)
        return ref

    def read(m, r, v, s):
        spec = prior(m, r)
        folder, out, cfg = d.station(m, r, v, s)
        receipt = load_json(out)
        file = folder / "complete.json"
        doc = load_json(file)
        assert cfg == doc["config"] and receipt["record"] == sha256_file(file)
        assert doc["job"] == receipt["job"] != receipt["checked"]
        assert doc["count"] == 16058 and receipt["grading"] == grading
        assert receipt["key"] == folder.name and receipt["plan"] == cfg["plan"]
        proof = spec["plans"][str(s)]["training"][v]
        assert doc["train"]["contract"] == cfg["training"] == proof
        assert (
            doc["train"]["initial"]
            == receipt["initial"]
            == starts.setdefault((r, s), receipt["initial"])
        )
        assert doc["train"]["final"] == receipt["final"] != receipt["initial"]
        raw = folder / "scores.npz"
        assert sha256_file(raw) == receipt["score"]
        with np.load(raw, allow_pickle=False) as a:
            values = dict(a)
        assert digest(values) == receipt["arrays"]
        key = "_".join((m, r, v, str(s)))
        assert key not in checks
        checks[key] = sha256_file(out)
        for a in (
            "steps",
            "batch",
            "n",
            "target_digest",
            "assignment",
            "denom",
            "tokens",
        ):
            assert proof[a] == totals.setdefault((m, r, s, a), proof[a])
        for a in ("ids", "input_digest"):
            assert proof[a] == totals.setdefault((r, s, v, a), proof[a])
        return values

    for i, j, r, v in np.ndindex(*expected):
        m, s = metrics.JUDGES[j], metrics.WRITERS[r]
        view = metrics.VIEWS[v]
        seed = d.SEEDS[i]
        data = read(m, s, view, seed)
        record = np.asarray(prior(m, s)["plans"][str(seed)]["tables"][view]["cube"])
        if r:
            assert np.array_equal(cube[i, j, v], record)
        cube[i, j, v] = record
        for t, (n, size) in metrics.N.items():

            def q(name):
                return data[t + "__" + name]

            for k in ("solver_a", "solver_b", "hidden", "conflict"):
                assert np.array_equal(q(k), found.setdefault((t, k), q(k)))
            keep = q("hidden").astype(bool)
            assert len(keep) == size and keep.sum() == n
            f = np.stack([q("full0"), q("full1")], -1)
            c = np.stack(
                [np.stack([q(e + "_0"), q(e + "_1")], -1) for e in metrics.ENDPOINTS],
                -2,
            )
            full[t][:, i, j, r, v] = f
            conflict[t][:, i, j, r, v] = c
            a_ok = q("solver_a")[keep, None].astype(bool)
            assert np.array_equal(c[:, 0], np.where(a_ok, f[keep], f[keep, ::-1]))
    assert len(checks) == 36 * fits
    manifest = dict(
        plan=docs,
        checks=checks,
        study=d.PLAN,
        frozen=sha256_file(d.letters.fc.RECEIPT),
        generation=sha256_file(d.__file__),
        analysis=sha256_file(metrics.__file__),
        script=sha256_file(__file__),
        conflict=digest(conflict),
        full=digest(full),
        table=digest({"counts": cube}),
    )
    return conflict, full, cube, manifest


def reference(fits):
    ref = d.REPORT / "order_by_letters" / f"summary_{fits}.json"
    old = load_json(ref)["result"]
    assert old["fits"] == fits
    return {
        k: {e: v["Shared"][e]["T"]["mean"] for e in metrics.ENDPOINTS}
        for k, v in old["panel"].items()
    }, sha256_file(ref)


def evaluate(fits, verify=False):
    conflict, full, cubes, sign = collect(fits)
    old, sign["prior"] = reference(fits)
    result = metrics.report(conflict, full, cubes, d.letters.locked(), old)
    path = d.DIR / f"summary_{fits}.json"
    doc = dict(manifest=sign, result=result)
    if not path.exists() and not verify:
        save_json(path, doc)
    assert load_json(path) == doc
    print(fits, "passed", result["passed"], "of 12", result["mae"])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("fits", type=int, choices=(1, 3))
    parser.add_argument("--verify", action="store_true")
    evaluate(**vars(parser.parse_args()))
