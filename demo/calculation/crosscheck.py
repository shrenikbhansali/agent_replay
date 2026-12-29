"""Offline identity tests for separately implemented formulas on synthetic outcomes."""

# ruff: noqa: E402
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
sys.path.append(str(HERE.parents[1] / "src/v4"))
import evaluate as e
import numpy as np
from v4 import head_math_report as ht, inherit_report as it, inherit_archive as ar

rng = np.random.default_rng(25593)
u = rng.random((3, 3, 64, 2, 2, 3, 13))
u[..., :8] = u[..., :8] > 0.5
u[..., 8:] *= 0.49
a, b = u[..., 0, 11], u[..., 0, 12]
u[..., 1:, 11:] = u[..., :1, 11:]
for k in (8, 9):
    u[..., 0, k] = a * u[..., 1, k] + b * u[..., 2, k]
z = ht.scores(u)
x = {
    k: {
        arm: {f: u[:, j, ..., ht.check.FIELDS.index(f)] for f in t}
        for j, arm in enumerate(ht.d.ARMS)
    }
    for k, t in [("grade", ht.check.FIELDS[:8]), ("prob", ht.check.FIELDS[8:])]
}
v = e.heading_effect(x)
assert set(z) == set(v), set(z) ^ set(v)
for k in z:
    assert np.allclose(z[k], v[k], rtol=0, atol=1e-8), k
print("Headings independent agreement", len(z))
flags = np.ones((121, 5), bool)
flags[::2, 0] = 0
flags[:, 1] = ~flags[:, 0]
flags[1:9, 3] = 0
flags[20:35, 4] = 0
for arms in [it.d.ARMS[:2], it.d.ARMS]:
    u = rng.integers(2, size=(3, len(arms), 121, 2, len(it.grade.a.NAMES)))
    m = dict(zip(it.grade.a.NAMES, np.moveaxis(u, -1, 0)))
    for correct, bad in (("yes", "bad"), ("draft", "draft_error")):
        m[bad] *= 1 - m[correct]
    m["path"] *= m["draft"]
    m["wrong_path"] *= m["draft_error"]
    x = dict(
        grade={arm: {k: m[k][:, j] for k in ar.FIELDS} for j, arm in enumerate(arms)},
        masks=dict(zip(("s0", "s1", "conflict", "hidden", "use"), flags.T)),
    )
    official = it.measures(u, flags, arms)
    v = e.transmission(x, False)
    for k, data in zip(("answers", "workload"), official):
        assert v[k].keys() == data.keys(), v[k].keys() ^ data.keys()
        for s, q in data.items():
            assert np.allclose(
                100 * (q[:, flags[:, 4]] if k == "workload" else q).mean(1),
                v[k][s]["fits"],
                rtol=0,
                atol=1e-8,
            ), (s, k)
    print("Student independent agreement", sum(map(len, official)))
