"""Check the within-problem replication independently against the released grades."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import numpy as np

from lead import ROOT, REPORT, STUDENTS, NAMES

KEY = "pass_length/"
HERE = ROOT / "paper/calculation"


def verify_archive(ref):
    assert (
        sha256((ROOT / "demo/calculation/width_release.py").read_bytes()).hexdigest()
        == ref["generator"]
    )
    source = HERE / "width.zip"
    assert sha256(source.read_bytes()).hexdigest() == ref["archive"]
    result = {}
    with ZipFile(source) as files:
        assert not files.testzip()
        assert len(files.namelist()) == len(set(files.namelist()))
        assert set(files.namelist()) == set(ref["hashes"])
        for k, sha in ref["hashes"].items():
            blob = files.read(k)
            assert sha256(blob).hexdigest() == sha
            if k.endswith(".npz"):
                with np.load(BytesIO(blob), allow_pickle=False) as data:
                    result[k[:-4]] = dict(data)
            elif k != "SHA256SUMS":
                base = "src/v4" if k == "pass_length_metrics.py" else "demo/calculation"
                assert (ROOT / base / k).read_bytes() == blob
    assert set(result) == set(STUDENTS)
    assert np.array_equal(*(v["eligible"] for v in result.values()))
    return result


def check_contrasts(report, observations):
    assert observations.shape[:4] == (3, 2, 2, 2)
    assert report["n"] == observations.shape[-1]
    a = observations.mean(-1) * 100
    gaps = a[..., 0] - a[..., 1]
    changes = gaps[:, 0] - gaps[:, 1]

    def check(v, expected):
        assert np.allclose(v["each"], expected, rtol=0, atol=1e-7)
        assert abs(expected.mean() - v["mean"]) < 1e-7

    for j, label in enumerate(("full", "pair")):
        e = report[label]
        for h, name in enumerate(("Logged", "Reflect")):
            check(e[name]["first"], a[:, h, j, 0])
            check(e[name]["last"], a[:, h, j, 1])
            check(e[name]["gap"], gaps[:, h, j])
            check(e[name]["average"], a[:, h, j].mean(-1))
        check(e["effect"], changes[:, j])
        gain = a[:, 1, j] - a[:, 0, j]
        check(e["gain_first"], gain[:, 0])
        check(e["gain_last"], gain[:, 1])
        check(e["gain"], gain.mean(-1))
    check(report["interaction"], changes[:, 0] - changes[:, 1])


def make_tables(g, official, table, fmt, ci):
    present = (REPORT / KEY / "release.json").is_file()
    assert present or g.pilot
    text = dict(trimFits=3 if present else 0)
    comparisons, levels = [], []
    if present:
        ref = official.report(KEY + "release")
        x = verify_archive(ref)
        inv = official.report(KEY + "inventory")
        assert (
            inv["strict"] == 149
            and inv["kept"]["unique"] == 256
            and inv["considered"]["n"] == 1796
        )
        assert inv["kept"]["length"]["3"] == 155
        supported = 0
        for model, data in x.items():
            path = KEY + model + "_3"
            doc = official.report(path)
            assert ref["sources"][model] == official.files[path + ".json"]
            assert doc["study"]["study"] == official.files[KEY + "inventory.json"]
            assert doc["analysis"] == ref["hashes"]["pass_length_metrics.py"]
            assert len(doc["checks"]) == 6
            r = doc["result"]
            assert r["fits"] == 3 and r["draws"] == 10000 and r["seed"] == 197603
            assert data["eligible"].sum() == 149 and len(data["eligible"]) == 256
            check_contrasts(r["primary"], data["pass"])
            check_contrasts(r["rational"], data["strict"][..., data["eligible"]])
            name = NAMES[model]
            for j, label in enumerate(("full", "pair", "interaction")):
                summary = r["primary"][label]
                exact = r["rational"][label]
                title = ["Full", "Pair", "Difference"][j]
                if j < 2:
                    for h, arm in enumerate(("Logged", "Reflect")):
                        values = [
                            summary[arm][key]["mean"]
                            for key in ("first", "last", "gap", "average")
                        ]
                        for k in ("winner_copy", "any_copy", "capped", "missing"):
                            diagnostic = data[k][:, h, j].mean() * 100
                            assert (
                                abs(np.mean(r["diagnostics"][k][h][j]) - diagnostic)
                                < 1e-7
                            )
                            values.append(diagnostic)
                        levels.append(
                            [
                                name,
                                title,
                                ["Original", "Reversed"][h],
                                *map(fmt, values),
                            ]
                        )
                    values = [
                        summary[k]["mean"] for k in ("gain_first", "gain_last", "gain")
                    ]
                    gains = list(map(fmt, values))
                    text["trim" + name + title + "Gain"] = gains[-1]
                    summary = summary["effect"]
                    exact = exact["effect"]
                else:
                    gains = [r"\textendash"] * 3
                if j != 1:
                    criterion = min(summary["each"]) > 0 and summary["joint"][0] > 0
                    assert (
                        criterion
                        == r["full_supported" if j == 0 else "difference_supported"]
                    )
                    supported += int(criterion)
                text["trim" + name + title] = fmt(summary["mean"])
                comparisons.append(
                    [
                        name,
                        title,
                        fmt(summary["mean"]),
                        ci(summary, "ci95"),
                        ci(summary, "joint"),
                        *map(fmt, summary["each"]),
                        fmt(exact["mean"]),
                        *gains,
                    ]
                )
        text["trimPassed"] = supported
    table("trimcomparisons", comparisons)
    table("trimlevels", levels)
    table("trimnotes", [r"\newcommand{\%s}{%s}" % kv for kv in text.items()])
