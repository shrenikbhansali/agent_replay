"""Tables for the experiment with all pairs of display variables balanced."""

from hashlib import sha256
from zipfile import ZipFile
import json
import numpy as np
from lead import ROOT, REPORT, STUDENTS, NAMES
from order_tables import compare

HERE = ROOT / "paper/calculation"
JUDGES = dict(
    ms24="Mistral",
    o332="OLMo",
    phi14="Phi",
    gr8="Granite",
    q314="Qwen",
    gemma412="Gemma",
)
TESTS = dict(gsm="GSM8K", svamp="SVAMP", tab="TabMWP")
ARMS = ("Afirst", "Bfirst", "Random")
ENDPOINTS = ("value", "wrong")
CONTRASTS = ("half", "AminusRandom", "RandomMinusB")
FOLDER = "joint_order/"


def reconcile(n, official):
    src = FOLDER + f"summary_{n}"
    packet = official.report(FOLDER + f"release_{n}")
    data = official.report(src)
    assert packet["source"] == official.files[src + ".json"]
    assert (
        packet["generator"]
        == sha256((ROOT / "demo/calculation/joint_release.py").read_bytes()).hexdigest()
    )
    meta = data["manifest"]
    assert len(meta["checks"]) == 36 * n
    assert len(meta["plan"]) == 12
    assert meta["analysis"] == packet["hashes"]["joint_metrics.py"]
    prior = f"order_by_letters/summary_{n}"
    old = official.report(prior)["result"]["panel"]
    forecast = official.report("letter_forecast/predictions")
    assert meta["prior"] == official.files[prior + ".json"]
    path = HERE / ("joint.zip" if n == 3 else "build/joint-first.zip")
    assert sha256(path.read_bytes()).hexdigest() == packet["archive"]
    with ZipFile(path) as a:
        assert a.testzip() is None and len(a.namelist()) == len(packet["hashes"])
        for k, v in packet["hashes"].items():
            blob = a.read(k)
            assert sha256(blob).hexdigest() == v
            if k.endswith((".py", ".md")):
                base = (
                    "src/v4"
                    if k in ("forecast_metrics.py", "joint_metrics.py")
                    else "demo/calculation"
                )
                assert (ROOT / base / k).read_bytes() == blob
        pred = json.loads(a.read("predictions.json"))
        assert pred["forecasts"] == forecast["forecasts"]
        baseline = {
            k: {e: v["Shared"][e]["T"]["mean"] for e in ENDPOINTS}
            for k, v in old.items()
        }
        assert baseline == pred["prior_shared"]
    result = data["result"]
    assert result["draws"] == 10000 and result["fits"] == n
    assert len(result["panels"]) == 36
    for s in STUDENTS:
        for e in ENDPOINTS:
            for k in ARMS + CONTRASTS:
                ref = result["primary"][s][e][k]
                check = packet["primary"][s][e][k]
                compare(ref, check)
                byfit = [
                    p[e][k]["fits"]
                    for key, p in result["panels"].items()
                    if key.split("/")[1] == s
                ]
                assert len(byfit) == 18 and np.allclose(np.mean(byfit, 0), ref["fits"])
                if k in CONTRASTS:
                    assert (
                        ref["holds"]
                        == check["holds"]
                        == (n == 3 and ref["joint"][0] > 0 and min(ref["fits"]) > 0)
                    )
    return result


def make_tables(g, official, table, fmt, ci):
    n = next((x for x in [3, 1] if (REPORT / FOLDER / f"release_{x}.json").exists()), 0)
    assert g.pilot or n == 3
    text = dict(jointFits=n)
    counts, summary, primary, individual, errors = [], [], [], [], []
    if n:
        result = reconcile(n, official)
        text["jointPassed"] = result["passed"]
        for j, name in JUDGES.items():
            info = result["inputs"][j]
            primary_log = np.asarray(info["chosen_by_position"])
            assert primary_log.shape == (n, 3, 2, 2)
            assert (primary_log.sum((2, 3)) == 1136).all()
            placement = 100 * primary_log.sum(2)[:, :, 0] / 1136
            frac = 100 * primary_log.sum(3)[:, 0, 0] / 1136
            assert np.allclose(frac, placement[:, 0]) and np.allclose(
                100 - frac, placement[:, 1]
            )
            assert np.allclose(placement, 50 * (1 + np.asarray(info["imbalances"])))
            counts.append(
                [
                    name,
                    *map(fmt, placement.mean(0)),
                    *map(fmt, frac),
                    *([r"\textendash"] * (3 - n)),
                ]
            )
            if j == "ms24":
                for a, value in zip(
                    ("Top", "Bottom", "Random"), placement.mean(0), strict=True
                ):
                    text["jointRate" + a] = fmt(value)
            for s in STUDENTS:
                for t, label in TESTS.items():
                    p = result["panels"]["/".join([j, s, t])]
                    values = [
                        p[k][a]["mean"] for k in ENDPOINTS for a in ARMS + ("half",)
                    ]
                    acc = p["full"]["mean"]
                    values.extend(acc[k]["mean"] for k in ARMS)
                    individual.append([name, NAMES[s], label, *map(fmt, values)])
        for s in STUDENTS:
            for k, title in zip(ENDPOINTS, ("Accuracy", "Error"), strict=True):
                x = result["primary"][s][k]
                if k == "value":
                    a, b = (x[arm]["mean"] for arm in ARMS[:2])
                    text["joint" + NAMES[s] + "GapA"] = fmt(a)
                    text["joint" + NAMES[s] + "GapB"] = fmt(b)
                summary.append(
                    [
                        NAMES[s],
                        title,
                        *[fmt(x[a]["mean"]) for a in ARMS],
                        fmt(x["half"]["mean"]),
                        ci(x["half"], "joint"),
                    ]
                )
                for key, label in zip(
                    CONTRASTS,
                    ("Half", r"A first $-$ Fresh", r"Fresh $-$ B first"),
                    strict=True,
                ):
                    z = x[key]
                    primary.append(
                        [
                            NAMES[s],
                            title,
                            label,
                            fmt(z["mean"]),
                            ci(z, "ci95"),
                            ci(z, "joint"),
                            *map(fmt, z["fits"]),
                            *([r"\textendash"] * (3 - n)),
                        ]
                    )
        for k, title in zip(ENDPOINTS, ("Accuracy", "Error"), strict=True):
            a = result["mae"][k]
            errors.append(
                [
                    title,
                    *[
                        fmt(a[key], 2)
                        for key in ("scaled", "zero", "common", "prior_shared")
                    ],
                ]
            )
    for target, rows in [
        ("jointsummary", summary),
        ("jointmain", primary),
        ("jointindividual", individual),
        ("jointinput", counts),
        ("jointerrors", errors),
    ]:
        table(target, rows)
    table("jointnotes", [r"\newcommand{\%s}{%s}" % kv for kv in text.items()])
