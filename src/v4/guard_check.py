"""Separate full pair enumeration, response exclusions and style comparison."""

from itertools import permutations
import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import feedback_audit as source, style_results as saved, ROOT
import check_guard as verify
import style

PLAN = "8fdac7168a493374426bd2ecbe1c3d98e0aa6653787c3f82793519e896dda061"


def styles():
    file = saved.PUBLIC / "style.json"
    doc = load_json(file)
    assert doc["raw"] == saved.RMB
    mats = []
    for k in saved.SUBJECTS:
        val, info = saved.runs.evidence(k, "rmb", verify=True)
        h = dict(info["config"])
        h["program_sha256"] = h.pop("code")
        info["config"] = h
        assert info == doc["sources"][k]
        mats.append(val["rmb"])
    x = np.stack(mats, axis=1)
    keep, z, _, _ = style.cohort(saved.rmb())
    assert x.shape == (1327, 3, 6) and keep.all()
    cells = (x[:, :, :3, None] > x[:, :, None, 3:]).transpose(0, 2, 3, 1)
    ref = load_json(source.DEST / "outsiders/style.json")
    results = {}
    for k, a in [
        ("all", np.array(list(permutations(range(3))))),
        ("balanced", style.swaps()),
    ]:
        rows = [
            verify.analyze(np.arange(3), a, v[np.arange(3), a].astype(np.int64), 1)
            for v in cells
        ]
        blocks = {
            name: verify.summarize([r for r, l in zip(rows, z, strict=True) if l == i])
            for i, name in enumerate(style.DOMAINS)
        }
        study = verify.finish(blocks)
        orig = ref["studies"]["strict"][k]
        for family, group in [
            (study["mean"], orig["mean"]),
            *[(study["tables"][d], orig["domains"][d]) for d in blocks],
        ]:
            for item in group["ordered"]:
                i, j = item["old"], item["later"]
                assert (
                    abs(
                        item["contrast_pp"]
                        - family["outcomes"]["full"]["effects"][i][j]
                    )
                    < 1e-9
                )
        e = np.array(study["mean"]["turnover"]).sum(0)
        for j, goal in [
            (0, 2),
            (2, 1 if k == "all" else 0),
            (4, 2 if k == "all" else 0),
        ]:
            np.testing.assert_allclose(e[:, j], goal, rtol=0, atol=1e-10)
        results[k] = study
    return results, [file, source.DEST / "outsiders/style.json", style.__file__]


def evaluate(panel):
    assert sha256_file(ROOT / "prereg/v4_guarded_verification.md") == PLAN
    if panel == "style":
        report, files = styles()
    else:
        grid = None
        if panel == "joint":
            raw, _, _, e = source.ref.grids.joint()
            assert e == load_json(source.ref.d.VISIBLE / "joint.json")["source"]
            grid = {t: np.sign(z).astype(np.int64) + 1 for t, z in raw.items()}
        files = [source.DEST / ("guard_" + panel + ".json")]
        report = verify.compute(
            source.ref.d.d.PPE, sorted(verify.ppe.TASKS), grid, load_json(files[0])
        )
    return dict(
        plan=PLAN,
        panel=panel,
        report=report,
        inputs=[
            sha256_file(f)
            for f in [__file__, verify.__file__, verify.ppe.__file__, *files]
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["public", "joint", "style"])
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    target = source.DEST / ("holdout_" + a.panel + ".json")
    x = evaluate(a.panel)
    if a.check or target.exists():
        assert x == load_json(target)
    else:
        save_json(target, x)
    print("verified", a.panel, sha256_file(target))
