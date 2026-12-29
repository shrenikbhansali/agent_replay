"""Rebuild all enrollment and answer grades. No private strings in reports."""

from collections import defaultdict
import numpy as np
from tiebench import hx, sha256_file, save_json, load_json
from . import judge_prose as run, explain_data as d, prose, prose_check as scorer
from .order_inputs import digest


def confirm(m, arm, seed, check):
    folder, cfg = run.station(m, arm, seed)
    meta, rows = run.t.collect(folder, cfg)
    import os

    assert os.environ["SLURM_JOB_ID"] != meta["job"]
    assert meta["training"]["contract"] == cfg["contract"] == run.training(cfg, None)[1]
    assert meta["training"]["initial"] != meta["training"]["final"]
    tok = d.p.tokenizers([m])[m]
    prompts = run.inputs(cfg)
    indexed = iter(zip(prompts, rows, strict=True))
    data = defaultdict(list)
    for part, (task, i, q, g, (s, x), (t, y)), flags, use in d.evaluation():
        w = (y if flags["s0"] else x).final if flags["conflict"] else None
        assert g != w
        values = []
        for mode in prose.MODES[1:]:
            (k, inp), z = next(indexed)
            assert k == z["id"] == i + ":" + mode
            assert z["n_in"] == len(inp) and inp == d.p.v.encode(
                tok, m, prose.text(q, s, t, mode)
            )
            values.append(scorer.point(z, g, w))
        data[task].append(
            (i, values, [flags[k] for k in ("s0", "s1", "conflict", "hidden")] + [use])
        )
    assert next(indexed, None) is None
    tables = {}
    reference = {}
    for task, target, n in zip(
        d.ROWS, (1319, 1000, 1000), (247, 181, 496), strict=True
    ):
        records = data[task]
        ids = [row[0] for row in records]
        scores = np.array([r[1] for r in records], np.int32)
        masks = np.array([r[2] for r in records], bool)
        assert len(set(ids)) == len(ids) and scores.shape == (
            len(ids),
            2,
            len(scorer.LABELS),
        )
        assert (
            masks[:, 3].sum() == n
            and masks[:, 4].sum() == target
            and masks[:, 3:].any(axis=1).all()
        )
        assert (
            (scores[:, :, :2].sum(2) <= scores[:, :, 5])
            & (scores[:, :, 3] <= scores[:, :, 0])
            & (scores[:, :, 4] <= scores[:, :, 1])
        ).all()
        tables[task] = scores
        tables[task + "_f"] = masks
        reference[task] = dict(
            ids=hx(ids),
            n=len(ids),
            totals=scores.sum(0).tolist(),
            flags=masks.sum(0).tolist(),
        )
    path = folder / "scores.npz"
    if not path.exists() and not check:
        np.savez_compressed(path, **tables)
    with np.load(path, allow_pickle=False) as z:
        assert sorted(z.files) == sorted(tables) and all(
            np.array_equal(tables[k], z[k]) for k in tables
        )
    report = dict(
        reader=m,
        arm=arm,
        seed=seed,
        protocol=run.PLAN,
        registry=cfg["registry"],
        program=sha256_file(__file__),
        source=sha256_file(folder / "complete.json"),
        output=meta["file"],
        job=meta["job"],
        early=meta["training"]["initial"],
        late=meta["training"]["final"],
        digest=digest(tables),
        measured=sha256_file(path),
        panels=reference,
    )
    record = run.OUT / "checks" / (folder.name + ".json")
    if not check and not record.exists():
        save_json(record, report)
    assert load_json(record) == report
    print(folder.name, hx(report), [(k, r["n"]) for k, r in reference.items()])


if __name__ == "__main__":
    confirm(**run.options(True))
