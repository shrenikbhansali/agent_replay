"""Export paired grades from B1 and diagnostic counts. Prespecified tests stay in evaluate.py."""

from common import D, R, read, get, sha, grade, normalize, prompt, draw
from confirm import assignments, freeze
from pilot_analysis import supported, aligned
from lock import tier
import numpy as np
import csv, json, math

commit = "ff404464c738e3070e1889fe419e5d88c7d79736"
z = freeze(commit)
t = get("B", "reserve")[: z["n"]]
b = json.loads((R / "B1.json").read_text())
assert b["lock"] == commit
x = read(D / "collect_B_8175119.gz")
before = read(D / "collect_B_8175119.prefilter.gz")
for r, s in zip(x["logs"], before["logs"], strict=True):
    assert all(r[k] == v for k, v in s.items())
    assert r["order"] == draw("B", r["data"], "native") and r["propensity"] == 0.5
    assert grade(r["data"], r["output"]["y"]) == r["keep"]
    assert prompt("B", r["data"], r["order"]) == r["prompt"]
    if r["keep"]:
        assert r["target"] == r["output"]["y"]
assert len(before["logs"]) == 2048 and sum(r["keep"] for r in x["logs"]) == 605
assert not set(normalize(j["q"]) for j in t) & set(
    normalize(r["data"]["q"]) for r in x["logs"]
)
assert all(
    prompt("B", dict(r, invisible=True), [i])
    == prompt("B", dict(r, invisible=False), [i])
    for r in t
    for i in [0, 1]
)
res = {}
records = {}
aux = {}
header = ["id", "article", "quartile", "answer_at_rank1", "answer_at_rank2"]
scores = []
mapping = []
sidecars = {}
for a in z["arms"]:
    res[a] = []
    for s in z["seeds"]:
        (p,) = D.glob(f"B1_{a}_{s}_[0-9]*.training.gz")
        h = read(p)
        path = p.with_name(p.name.replace(".training.gz", ".gz"))
        d = read(path)
        job = d["info"]["job"]
        assert b["runs"][job][0] == sha(path.read_bytes())
        sidecars[job] = sha(p.read_bytes())
        aligned(records.setdefault(s, h), h)
        same = 0
        for ordinal, ((r, order, label, y), row) in enumerate(
            zip(assignments(z, a, s, x), h["rows"], strict=True)
        ):
            assert row["target"] == label == y and grade(r, y)
            assert row["id"] == r["id"] and order == row["order"]
            assert prompt("B", r, order) == row["prompt"]
            original = draw("B", r, "native")
            if original == order:
                same += 1
                assert row["prompt"] == prompt("B", r, original)
            mapping.append(
                [
                    s,
                    a,
                    ordinal,
                    r["id"],
                    tier(r, z["cuts"]) + 1,
                    original[0] + 1,
                    order[0] + 1 if order else 0,
                    supported(r, order[0]) if order else 0,
                    sha(y.encode()),
                    row["loss_units"],
                ]
            )
        arr = []
        for mode in z["rank_order"]:
            vals = np.array([u["passed"] for u in d["result"][mode]], dtype=np.int8)
            arr.append(vals)
            header.append(f"{a}_{s}_{mode}")
            scores.append(vals)
        res[a].append(arr)
        changed_grade = sum(
            grade(r, y["y"]) != g
            for r, y, g in zip(t[:16], d["result"]["repeat"], arr[0][:16], strict=True)
        )
        aux[job] = [a, s, same, int(changed_grade)]
    res[a] = np.stack(res[a])
    assert np.allclose(res[a].mean((0, 2)) * 100, b["policies"][a]["accuracy"])
ref = json.loads((R / "B1_reference.json").read_text())
path = D / ("reference_" + ref["job"] + ".gz")
assert sha(path.read_bytes()) == ref["sha256"]
for mode, outputs in read(path)["result"].items():
    header.append("frozen_" + mode)
    scores.append(
        [int(grade(r, v["output"]["y"])) for r, v in zip(t, outputs, strict=True)]
    )
with (R / "B1_grades.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(header)
    for r, vs in zip(t, np.stack(scores).T, strict=True):
        w.writerow(
            [
                r["id"],
                r["group"],
                tier(r, z["cuts"]) + 1,
                supported(r, 0),
                supported(r, 1),
                *vs,
            ]
        )
with (R / "B1_assignments.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "seed",
            "arm",
            "ordinal",
            "id",
            "quartile",
            "original_rank",
            "assigned_rank_or_zero",
            "answer_present",
            "answer_sha256",
            "response_tokens",
        ]
    )
    w.writerows(mapping)
(R / "B1_checks.json").write_text(
    json.dumps(
        dict(
            training_hashes=sidecars,
            notes="arm, seed, unchanged contexts of 512, grade changes on 16 repeat prompts",
            checks=aux,
        ),
        indent=1,
        sort_keys=True,
    )
    + "\n"
)
print("changed repeat grades", sum(x[-1] for x in aux.values()))
