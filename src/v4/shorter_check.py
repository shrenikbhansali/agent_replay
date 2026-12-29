"""Check the training stream and grade all order and representation swaps."""

from collections import defaultdict
import gzip
import os
import json
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import shorter_run as run, shorter_data as d, path_check as grader
from .order_inputs import digest


def verify(tr, rows, seed, arm):
    originals, _ = d.d.assign(tr, seed, "p50")
    assert len(tr) == len(originals) == len(rows) == 5088
    for (x, t, e), (uid, views, pair, _), (old, draw, edit) in zip(
        rows,
        sorted(tr, key=lambda r: d.d.order(r[0], "order", seed)),
        originals,
        strict=True,
    ):
        assert x == old and edit is None
        valid = [q for q in pair if q]
        target = draw
        if arm != "D" and len(set(map(len, valid))) > 1:
            target = (min if arm.endswith("S") else max)(valid, key=len)
        if arm.startswith("J"):
            assert t == draw
            if target != t:
                k, token, code = e
                assert (
                    token == target[k] != draw[k]
                    and target[:k] == draw[:k]
                    and code == 2
                )
            else:
                assert e is None
        else:
            assert t == target and e is None


FIELDS = (
    "final",
    "error",
    "true_path",
    "false_path",
    "ended",
    "formatted",
    "one_line",
    "only_final",
    "only_wrong",
    "out_tokens",
    "loose",
    "loose_wrong",
)


def analysis(outputs, reader):
    _, rows = list(d.d.cache.decode(d.path(reader)[0]))
    groups = defaultdict(dict)
    assert len(rows) == len(outputs) == len(set(x[0] for x in rows))
    for key, task, uid, variant, short, pos, right, wrong, unique in rows:
        r = outputs[key]
        ans, last = grader.parse(r)
        val = ans[-1] if ans else None
        a = grader.canonical(right)
        b = grader.canonical(wrong)
        assert a and (not b or a[-1] != b[-1])
        fields = [
            val == a[-1],
            bool(b and val == b[-1]),
            bool(b and ans == a),
            bool(b and ans == b),
            r["ended"],
            bool(ans),
            len(ans) == 1,
            ans == (a[-1],),
            bool(b and ans == (b[-1],)),
            r["n_out"],
            last == a[-1],
            bool(b and last == b[-1]),
        ]
        group = groups[variant + "_" + task]
        k = (short if variant != "original" else 0, pos)
        desc = [short if variant == "original" else 1, unique, int(bool(wrong))]
        original, tests = group.setdefault(uid, (desc, {}))
        assert desc == original and k not in tests
        tests[k] = fields
    scores = {}
    reports = {}
    for k, items in groups.items():
        cells = 1 if k.startswith("original") else 2
        data = np.asarray(
            [
                [[obs[j, p] for p in (0, 1)] for j in range(cells)]
                for desc, obs in items.values()
            ],
            dtype=np.int16,
        )
        info = np.asarray([desc for desc, obs in items.values()], dtype=np.int16)
        assert data.shape == (len(items), cells, 2, len(FIELDS))
        assert (data[:, :, :, 0] + data[:, :, :, 1] <= 1).all()
        scores[k] = data
        scores[k + "_meta"] = info
        reports[k] = dict(
            n=len(items),
            membership=hx(list(items)),
            fields=list(FIELDS),
            totals=data.sum(axis=0).tolist(),
        )
    assert len(reports) == 12
    return scores, reports


def check_fit(reader, arm, seed, check=False):
    fold, cfg = run.station(reader, arm, seed)
    rec = load_json(fold / "complete.json")
    assert rec["config"] == cfg and rec["job"] != os.environ["SLURM_JOB_ID"]
    tr, ev, ref = d.load(reader)
    rows, proof = d.assign(tr, seed, arm)
    assert proof == ref["arms"][str(seed)][arm] == rec["train"]["contract"]
    verify(tr, rows, seed, arm)
    path = fold / (rec["job"] + ".json.gz")
    assert rec["outputs"] == sha256_file(path)
    stat = rec["train"]
    assert (
        stat["initial"] != stat["final"]
        and len(stat["losses"]) == 318
        and np.isfinite(stat["losses"]).all()
    )
    with gzip.open(path, "rt") as f:
        outputs = json.load(f)
    bucket = {}
    for (key, expected), r in zip(ev, outputs, strict=True):
        assert key == r["id"] and len(expected) == r["n_in"] and key not in bucket
        assert 0 < r["n_out"] <= 96 and (r["ended"] or r["n_out"] == 96)
        bucket[key] = r
    assert len(bucket) == rec["n"] == ref["n"]
    z, meta = analysis(bucket, reader)
    packed = fold / "scores.npz"
    if not check and not packed.exists():
        np.savez_compressed(packed, **z)
    with np.load(packed, allow_pickle=False) as b:
        assert sorted(z) == sorted(b.files)
        assert all(np.array_equal(z[k], b[k]) for k in z)
    receipt = dict(
        task=fold.name,
        plan=d.PLAN,
        measured=sha256_file(packed),
        digest=digest(z),
        enrollment=cfg["pack"],
        config=sha256_file(fold / "complete.json"),
        archive=rec["outputs"],
        program=sha256_file(__file__),
        validation=sha256_file(grader.__file__),
        early=stat["initial"],
        late=stat["final"],
        job=rec["job"],
        gpu=rec["gpu"],
        panels=meta,
    )
    out = d.OUT / "checks" / (fold.name + ".json")
    if not check and not out.exists():
        save_json(out, receipt)
    assert load_json(out) == receipt
    print("checked", fold.name, len(outputs), receipt["digest"], flush=True)


if __name__ == "__main__":
    check_fit(**run.args(True))
