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

from v4 import digit_effects as de

for n in (1, 3):
    table = {k: rng.integers(2, size=(n, 6, 121, 2)) for k in de.READOUT}
    x = dict(
        grade={
            arm: {k: z[:, j] for k, z in table.items()}
            for j, arm in enumerate(de.ORDER)
        },
        masks=dict(zip(("s0", "s1", "conflict", "hidden", "use"), flags.T)),
    )
    r = e.summary("digit-o37-gsm", x, {}, 0)
    for k in de.MAIN:
        good = table[k]
        if k.endswith("error") or k == "bad":
            good = 1 - good
        display = np.where(flags[:, 0], good[..., 0], good[..., 1])
        reverse = np.where(flags[:, 0], good[..., 1], good[..., 0])
        a = (display - reverse)[:, :, flags[:, 3]].mean(-1) * 50
        lhs = a[:, 0] - a[:, 1] - a[:, 4] + a[:, 5]
        assert np.allclose(r["questions"][k + "_H"]["fits"], lhs, rtol=0, atol=1e-8)
        for j, arm in enumerate(de.ORDER):
            rates = 100 * table[k][:, j, flags[:, 4]].mean((1, 2))
            assert np.allclose(
                r["full"][arm + "_" + k]["fits"], rates, rtol=0, atol=1e-8
            )
print("Verified the four within-teacher contrasts and all associated student rates.")

# Replicate the six all-step transfer readouts on both orientations,
# including nonconflicts and missing or multiple-line replies.
from v4 import checked_grade as cg, checked_report as cr, checked_bank as cb

for nm in (1, 2):
    count = 47
    x = rng.integers(2, size=(3, 3, count, nm, 2, len(cg.NAMES)))
    x[..., 1] *= 1 - x[..., 0]
    x[..., 2:4] *= x[..., :2]
    flag = rng.integers(2, size=(count, 3)).astype(bool)
    flag[flag[:, 2], 1] = ~flag[flag[:, 2], 0]
    inputs = dict(
        masks=dict(zip(("s0", "s1", "hidden"), flag.T)),
        grade={
            a: {k: x[:, j, ..., i].astype(float) for i, k in enumerate(cg.NAMES)}
            for j, a in enumerate(("F", "L", "Draw"))
        },
    )
    out = e.relay(inputs)
    for col, mode in enumerate(("choose",) if nm == 1 else ("work", "direct")):
        for key, record in zip(
            (mode, mode + "_full"), cr.measures(x[:, :, :, col], flag)
        ):
            assert out[key].keys() == record.keys()
            for k, v in record.items():
                assert np.allclose(out[key][k]["fits"], v.mean(1) * 100), k

examples = []
replies = [[], []]
for i in range(70):
    v = ["3\n6", "5\n6"] if i < 40 else [None, "5\n6"]
    examples.append([str(i), "q", "s", "t", v, "6", ["m", "n"]])
    for j in (0, 1):
        pair = ["5\n6"] * 2 if i >= 40 else v[:: 1 - 2 * j]
        if i < 6:
            pair = pair[::-1]
        if i in (6, 7):
            pair = ["4\n6", "5\n6"]
        if i in (8, 9):
            pair = [v[1], v[1]] if j else pair
        if i in (10, 11):
            pair = [v[0], v[0]]
        if i in (12, 13):
            pair = v
        replies[j].extend([dict(raw=x, ended=True) for x in pair])
_, assignments, stats = cb.selection(examples, replies)
flag = np.asarray(assignments)
x = dict(grade={})
for j, a in enumerate(("F", "L")):
    indices = flag[:, 1 + 2 * j : 3 + 2 * j]
    d = {"left": (indices == 0)[None] * 1.0, "right": (indices == 1)[None] * 1.0}
    for k, i in zip(("tie", "valid", "matched", "changed", "kept"), (0, 5, 6, 7, 8)):
        d[k] = np.broadcast_to(flag[None, :, i, None], d["left"].shape).astype(float)
    x["grade"][a] = d
for k, v in e.lessons(x)["records"].items():
    s = (
        4
        if k.endswith("_replies")
        else (2 if k.startswith(("before_", "kept_")) else 1)
    )
    assert abs(v["mean"] * s * len(examples) / 100 - stats.get(k, 0)) < 1e-8, k
assert stats["tie_pass"] == 38 and stats["tie_match"] == 36
print(
    "Rebuilt every all-step student effect and every teacher flow count independently."
)
