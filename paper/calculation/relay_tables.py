"""Cross-check independent-collection results from archived arrays and receipts."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from lead import ROOT, REPORT, STUDENTS, NAMES, TASKS, N

HERE = ROOT / "paper/calculation"
BASE = "single_chain/"


def rebuild(ref, n):
    assert (
        sha256((ROOT / "demo/calculation/relay_release.py").read_bytes()).hexdigest()
        == ref["generator"]
    )
    path = HERE / ("relay.zip" if n == 3 else "build/relay-first.zip")
    assert sha256(path.read_bytes()).hexdigest() == ref["archive"]
    arrays = {}
    with ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist()) == len(ref["hashes"])
        for k, h in ref["hashes"].items():
            blob = z.read(k)
            assert sha256(blob).hexdigest() == h
            if k.endswith(".npz"):
                with np.load(BytesIO(blob), allow_pickle=False) as f:
                    arrays[k[:-4]] = dict(f)
            elif k.endswith((".md", ".py")):
                assert (ROOT / "demo/calculation" / k).read_bytes() == blob
    return arrays


def make_tables(g, official, table, fmt, ci, save):
    n = next((i for i in [3, 1] if (REPORT / BASE / f"release_{i}.json").exists()), 0)
    assert n == 3 or g.pilot
    notes = {"relayN": n}
    paths = []
    if n:
        ref = official.report(BASE + f"release_{n}")
        result = ref["result"]
        assert (
            result["fits"] == n
            and result["draws"] == 10000
            and result["seed"] == 199804
        )
        arrays = rebuild(ref, n)
        bank = []
        panels = []
        levels = []
        effects = []
        changes = []
        figure = {}
        assert len(ref["inputs"]) == 8 * 2 * n
        for tag, h in ref["inputs"].items():
            path = (
                BASE
                + ("bank/" if tag.endswith(("_Middle", "_Last")) else "checks/")
                + tag
            )
            official.report(path)
            assert official.files[path + ".json"] == h
        for m in STUDENTS:
            child = next(k for k in STUDENTS if k != m)
            names = [NAMES[m], NAMES[child]]
            for i in range(n):
                for h in ("AB", "BA"):
                    code = BASE + f"bank/{m}_{199001+i}_{h}_"
                    first, last = [
                        official.report(code + k) for k in ("Middle", "Last")
                    ]
                    a, b = first["stats"], last["stats"]
                    assert first["kept"] == 3904 and a["ties"] == 1069
                    assert last["kept"] == b["single_used"] + b["tie_used"]
                    assert b["tie_asked"] == 1036 and b["single_asked"] == 768
                    bank.append(
                        names
                        + [
                            i + 1,
                            h,
                            a["chosen_first"],
                            b["tie_passed"],
                            b["single_passed"],
                            b["tie_used"],
                            b["single_used"],
                            b["tie_first"],
                            b["tie_fresh_first"],
                        ]
                    )
            for t, size in zip(TASKS, N, strict=True):
                raw = arrays[m][t]
                assert raw.shape == (n, 2, 2, size, 2, 2, 9)
                case = result["panels"][m][t]["work"]
                means = 100 * raw[:, :, :, :, 0].mean(3)
                assert np.allclose(means, case["levels"])
                # [fit,history,display,order,field]
                delta = means[:, :, :, 0] - means[:, :, :, 1]
                gaps = (delta[:, 0] - delta[:, 1]) / 2
                line = names + [NAMES[t]]
                row = line.copy()
                for a, arr in zip(
                    ("linked", "independent", "reduction"),
                    (gaps[:, 0], gaps[:, 1], gaps[:, 0] - gaps[:, 1]),
                    strict=True,
                ):
                    for k, j, sign in (("accuracy", 0, 1), ("mistake", 1, -1)):
                        p = case["contrasts"][a][k]
                        assert np.allclose(arr[:, j] * sign, p["fits"])
                        assert abs(sign * arr[:, j].mean() - p["mean"]) < 1e-8
                        row.append(
                            fmt(p["mean"])
                            + (" " + ci(p, "joint") if a != "independent" else "")
                        )
                panels.append(row)
                # Descriptive post hoc check. Require all four answers on one
                # problem in one fit to exactly follow the selected operation list.
                path = line + [n * size]
                for u, arm in enumerate(("linked", "independent")):
                    for field, key, sign in ((7, "exact", 1), (8, "wrong_path", -1)):
                        estimate = gaps[:, u, field] * sign
                        assert np.allclose(
                            estimate, case["contrasts"][arm][key]["fits"]
                        )
                        path.append(fmt(estimate.mean()))
                    v = raw[:, :, u, :, 0]
                    assert np.all(v[..., 7:9] <= v[..., :2])
                    assert np.all(v[..., 7] + v[..., 8] <= 1)
                    for j in [0, 1]:
                        hit = (
                            v[:, 0, :, j, 7]
                            & v[:, 0, :, 1 - j, 8]
                            & v[:, 1, :, 1 - j, 7]
                            & v[:, 1, :, j, 8]
                        )
                        path.append(int(hit.sum()))
                paths.append(path)
                values = means[..., 0].mean(0)
                effects.append(gaps.mean(0)[:, [0, 1]] * np.array([1, -1]))
                changes.extend(values[:, 1].mean(1) - values[:, 0].mean(1))
                if t == "gsm":
                    figure[m] = values[:, :, 0] - values[:, :, 1]
                levels.append(
                    line + [fmt(q) for q in means[..., 0].mean(0).reshape(-1)]
                )
            for k, name in (("linked", "Linked"), ("reduction", "Reduction")):
                count = sum(
                    result["panels"][m][t]["work"]["contrasts"][k]["meets"]
                    for t in TASKS
                )
                assert count == result["counts"][m][k]
                notes["relay" + NAMES[m] + name] = count
        for idx, arm in enumerate(("Linked", "Fresh")):
            for endpoint, metric in enumerate(("Accuracy", "Error")):
                notes["relay" + arm + metric] = fmt(
                    np.mean(np.abs(np.array(effects)[:, idx, endpoint]))
                )
        for i, k in (
            (3, "Total"),
            (6, "Along"),
            (7, "Opposite"),
            (10, "FreshAlong"),
            (11, "FreshOpposite"),
        ):
            notes["relayPath" + k] = f"{sum(v[i] for v in paths):,}"
        notes["relayChange"] = fmt(np.mean(changes), 2)
        notes["relayLow"] = fmt(min(changes), 2)
        notes["relayHigh"] = fmt(max(changes), 2)
        for h, letter in enumerate(("AB", "BA")):
            selected = [v for v in bank if v[3] == letter]
            notes["relayFirst" + letter] = fmt(
                100 * sum(v[4] for v in selected) / (1069 * len(selected))
            )
            notes["relayMiddle" + letter] = fmt(
                100 * sum(v[9] for v in selected) / sum(v[7] for v in selected)
            )
            for m in STUDENTS:
                notes["relayGap" + NAMES[m] + letter] = fmt(figure[m][h, 0])
                notes["relayShuffled" + NAMES[m] + letter] = fmt(figure[m][h, 1])
        notes["relayMin"] = min(v[7] + v[8] for v in bank)
        notes["relayMax"] = max(v[7] + v[8] for v in bank)
        from lead import schematic

        schematic(figure["o37"], save)
        table("relaybank", bank)
        table("relayest", panels)
        table("relaylevels", levels)
    table("relaypaths", paths)
    table("relaynotes", [r"\newcommand{\%s}{%s}" % kv for kv in notes.items()])
