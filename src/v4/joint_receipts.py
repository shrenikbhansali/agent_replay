"""Cross-check hard joint rankings and export aggregate-only 64-row counts."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from tiebench import assert_privacy_clean
from . import reference_totals as ref, joint_witness as runs
import audit_joint as audit


def read(path):
    return json.loads(path.read_bytes())


def generate(task, raw, models, folder, check):
    root = ref.ROOT
    upper = read(root / (task + "_upper.json"))
    assert models == upper["models"] == audit.MODELS
    original = read(root.parent / "leaders.json")["results"][task]["original"]["points"]
    x, meta = ref.style_data.ppe.load(ref.d.d.PPE, task)
    # Independent occurrence enumeration and scoring from the released arrays.
    table, release = audit.tables(x, raw)
    refs = meta["models"][:13]
    assert refs == upper["reference_labels"]
    report = dict(
        task=task,
        judges=models,
        references=refs,
        original=original + upper["reference"],
        baseline=audit.blocks(release).tolist(),
        cases={},
    )
    for rule, g in audit.TARGETS[task].items():
        source = root / "margins" / f"{task}_{rule}_{g}_6.json"
        old = read(source)
        assert (
            old["proof"]
            == sha256((root / (task + "_upper.json")).read_bytes()).hexdigest()
        )
        assert old["score"] == upper["reference"] and old["requested"] == g
        assert len(old["witnesses"]) == 720 and not old["missing"]
        p = min(upper["bounds"][rule], key=lambda v: v["upper"])
        assert p["upper"] == g
        support = audit.support(table, release, p)
        vectors = audit.read_choices(runs.LOCAL, task, rule)
        panels = audit.recompute(table, vectors)
        records = []
        for i, (z, v) in enumerate(zip(old["witnesses"], panels, strict=True)):
            records.append(
                dict(
                    parts=v.tolist(),
                    points=z["points"],
                    gaps=z["gaps"],
                    edits=[z["row_edits"], z["slot_edits"]],
                    order=z["order"],
                    selection=z["fingerprint"],
                )
            )
        report["cases"][rule] = dict(
            target=g, bound=dict(p, maxima=support), records=records
        )
    count = audit.verify(task, report, (table, release, runs.LOCAL))
    print(task, count, "full rechecks", audit.negative(report), flush=True)
    assert_privacy_clean(report)
    # This local directory and the per-item files it contains never enter the archive.
    folder.mkdir(parents=True, exist_ok=True)
    if not check and not (folder / f"{task}.npy").exists():
        np.save(folder / f"{task}.npy", raw, allow_pickle=False)
    assert np.array_equal(np.load(folder / f"{task}.npy", allow_pickle=False), raw)
    dest = root / (task + "_records.json")
    data = (
        json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()
    if not check and not dest.exists():
        with open(dest, "xb") as f:
            f.write(data)
    assert data == dest.read_bytes()
    print(dest.name, len(data), sha256(data).hexdigest())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs, names, _, provenance = ref.grids.joint()
    f = ref.d.VISIBLE / "joint.json"
    assert (
        sha256(f.read_bytes()).hexdigest() == ref.GRID
        and read(f)["source"] == provenance
    )
    z = ref.grids.apply(inputs, "primary")
    for t in audit.TARGETS:
        generate(t, z[t], names, args.folder, args.check)


if __name__ == "__main__":
    main()
