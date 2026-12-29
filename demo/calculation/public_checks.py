"""Recover the public-list results only from the per-problem numeric outcomes."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = (
    "pass",
    "strict",
    "missing",
    "capped",
    "winner_copy",
    "any_copy",
    "copy",
    "number",
    "length",
)
TREATMENTS = dict(
    reflected=("Logged", "Reflect"),
    all=("Early", "Late", "Logged", "Draw", "base"),
    factorial=("Logged", "Draw", "Restore", "Whole", "Shared"),
)


def measure(file, series, n):
    import mechanics as scoring

    with np.load(file, allow_pickle=False) as data:
        policies = TREATMENTS[series]
        expected = {h + "_" + key for h in policies for key in NAMES} | {"rational"}
        if series == "reflected":
            expected.add("two")
        assert set(data) == expected
        mask = data["rational"]
        assert mask.shape == (640,) and mask.dtype == bool and mask.any()
        marked = {}
        for h in policies:
            a = {}
            for key in NAMES:
                arr = data[h + "_" + key]
                assert arr.shape == (1 if h == "base" else n, 640, 3)
                assert arr.dtype == (np.uint16 if key == "length" else np.uint8)
                assert np.all(arr <= (1536 if key == "length" else 1))
                a[key] = arr.astype(np.float64)
            assert np.all(a["winner_copy"] <= a["any_copy"])
            assert np.all(a["copy"] <= a["any_copy"])
            # A numeric key can be readable even when another candidate cannot.
            # Use strict grades only where all candidates support that definition.
            assert not np.any(a["strict"][:, mask] > 1)
            marked[h] = a
        out = {}
        subsets = [
            ("all", np.ones(640, bool), "pass"),
            ("rational", mask, "strict"),
        ]
        if series == "reflected":
            two = data["two"]
            assert two.shape == (640,) and two.dtype == bool and two.sum() == 501
            subsets.extend([("two", two, "pass"), ("many", ~two, "pass")])
        for label, subset, metric in subsets:
            if series == "reflected":
                # Reuse the two-history statistic without changing its bootstrap draws.
                result = scoring.panel(
                    dict(Logged=marked["Logged"], Draw=marked["Reflect"]),
                    subset,
                    metric,
                )
                s = result["statistics"]
                s["Reflect"] = s.pop("Draw")
                c = result["contrasts"]
                c["Logged_Reflect"] = c.pop("Logged_Draw")
            else:
                result = scoring.panel(marked, subset, metric)
            for key, other in result["contrasts"].items():
                i, j = key.split("_")
                scale = 50 if i == "Early" else 100
                v = marked[i][metric][:, subset, :] - marked[j][metric][:, subset, :]
                delta = scale * (v[:, :, 0] - v[:, :, 1]).mean(1)
                assert np.allclose(delta, other["gap"]["each"], rtol=0, atol=1e-9)
            if series == "factorial":
                r = result["history"]
                prescribed = result["contrasts"]["Logged_Draw"]["gap"]["estimate"]
                restored = r["Restore_Whole"]["gap"]["estimate"]
                assert np.isclose(
                    r["interaction"]["gap"]["estimate"], prescribed - restored
                )
            out[label] = result
    return out


def run(home):
    from pathlib import Path

    assert __debug__
    home = Path(home)
    for row in (home / "SHA256SUMS").read_text().splitlines():
        digest, name = row.split("  ")
        assert Path(name).name == name
        assert sha256((home / name).read_bytes()).hexdigest() == digest, name
    book = json.loads((home / "grades.json").read_bytes())
    assert book["writers"] == ["o37", "qwen3"] and book["fits"] in (1, 3)
    assert book["series"] == (
        ["all"] if book["fits"] == 1 else ["all", "factorial", "reflected"]
    )
    recovered = {}
    for m in book["writers"]:
        for stage in book["series"]:
            k = m + "_" + stage
            q = measure(home / (k + ".npz"), stage, book["fits"])
            for label, r in q.items():
                assert (
                    book["digests"][k][label]
                    == sha256(
                        json.dumps(r, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                )
            a = q["all"]
            print(m, stage, "problems", a["n"], "fits", book["fits"])
            for p, z in {**a["contrasts"], **a.get("history", {})}.items():
                u = z["gap"]
                print(
                    p,
                    round(u["estimate"], 3),
                    "paired interval",
                    [round(v, 3) for v in u["adjusted2"]],
                )
            assert q["rational"]["n"] == book["rational"] == 341
            if stage != "all":
                shared = ("Logged", "Draw") if stage == "factorial" else ("Logged",)
                with np.load(home / (m + "_all.npz"), allow_pickle=False) as x, np.load(
                    home / (k + ".npz"), allow_pickle=False
                ) as y:
                    same = {"rational"} | {
                        h + "_" + field for h in shared for field in NAMES
                    }
                    for f in same:
                        assert np.array_equal(x[f], y[f]), f
                for h in shared:
                    assert (
                        a["statistics"][h]
                        == recovered[m + "_all"]["all"]["statistics"][h]
                    )
            recovered[k] = q
    return recovered


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, help="Full table as optional JSON")
    args = parser.parse_args()
    outcome = run(HERE)
    if args.out:
        with args.out.open("x") as f:
            json.dump(outcome, f, sort_keys=True)
