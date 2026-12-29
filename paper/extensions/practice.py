"""Two retrospective evaluations on archived decisions. No training or network."""

import argparse
import hashlib
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / "results/v4"
PAPERS = ROOT / "paper"
inputs = {}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read(name):
    p = REPORT / (name + ".json")
    data = p.read_bytes()
    inputs[str(p.relative_to(ROOT))] = digest(data)
    return json.loads(data)


def archive(name, part):
    p = PAPERS / "calculation" / (name + ".zip")
    inputs[str(p.relative_to(ROOT))] = digest(p.read_bytes())
    with ZipFile(p) as z:
        hashes = {r[66:]: r[:64] for r in z.read("SHA256SUMS").decode().splitlines()}
        assert set(z.namelist()) == set(hashes) | {"SHA256SUMS"}
        for k, v in hashes.items():
            assert digest(z.read(k)) == v
        with np.load(BytesIO(z.read(part + ".npz")), allow_pickle=False) as a:
            return dict(a)


def pct(x):
    return float(100 * np.mean(x))


def genselect():
    inv = read("wild/sample")
    assert inv["training"]["chosen"]["n"] == 2048
    assert inv["test"]["chosen"]["unique"] == 640
    rows = {}
    for m in ["o37", "qwen3"]:
        main = read(f"public_order/{m}_3")
        prev = read(f"wild/{m}_all_3s")
        wide = read(f"pass_length/{m}_3")
        assert main["test"] == prev["included"]
        assert prev["views"] == ["first", "last", "original"]
        data = archive("selection", m + "_reflected")
        orig = archive("selection", m + "_all")
        assert np.array_equal(data["Logged_pass"], orig["Logged_pass"])
        assert np.array_equal(data["rational"], orig["rational"])
        assert data["Logged_pass"].shape == (3, 640, 3)
        assert orig["base_pass"].shape == (1, 640, 3)
        two = data["two"]
        assert two.dtype == bool and two.sum() == 501
        table = {}
        for sub, mask in [
            ("all", np.ones(640, bool)),
            ("two", two),
            ("many", ~two),
            ("rational", data["rational"]),
        ]:
            grade = "strict" if sub == "rational" else "pass"
            ref = main["results"][sub]
            # Position 2 means the original order actually seen in the release.
            # A gap experiment on first / last is a separate statistic.
            x, y = [
                data[z + "_" + grade][:, mask, :].astype(float)
                for z in ("Logged", "Reflect")
            ]
            base = orig["base_" + grade][0, mask, 2].astype(float)
            assert x.shape == y.shape and x.shape[1] == ref["n"]
            np.testing.assert_allclose(
                [pct(a[:, :, 2]) for a in (x, y)],
                [
                    ref["statistics"][z]["original"]["estimate"]
                    for z in ("Logged", "Reflect")
                ],
            )
            diff = y[:, :, 2] - x[:, :, 2]
            series = 100 * diff.mean(1)
            old = ref["contrasts"]["Logged_Reflect"]
            np.testing.assert_allclose(series, -np.array(old["original"]["each"]))
            gap = pct(x[:, :, 0] - x[:, :, 1] - y[:, :, 0] + y[:, :, 1])
            assert abs(gap - old["gap"]["estimate"]) < 1e-9
            good = (diff > 0).sum(1)
            bad = (diff < 0).sum(1)
            assert np.all(good - bad == diff.sum(1))
            table[sub] = dict(
                n=int(mask.sum()),
                base=pct(base),
                logged=pct(x[:, :, 2]),
                reflected=pct(y[:, :, 2]),
                change=pct(diff),
                per_fit=series.tolist(),
                nominal_95=[-v for v in old["original"]["ci95"][::-1]],
                corrected_count=good.tolist(),
                new_miss_count=bad.tolist(),
                fraction_changing=pct(diff != 0),
                extreme_gap_change=gap,
                first_vs_last_interval=old["gap"]["adjusted2"],
            )
        # Difference between changing one supervised token and changing the display.
        draws = orig["Logged_pass"].astype(float) - orig["Draw_pass"].astype(float)
        one = pct(draws[:, :, 0] - draws[:, :, 1])
        assert (
            abs(
                one
                - prev["results"]["all"]["contrasts"]["Logged_Draw"]["gap"]["estimate"]
            )
            < 1e-8
        )
        full = archive("width", m)["pass"].astype(float)
        assert full.shape == (3, 2, 2, 2, 256)
        gaps = 100 * (full[:, :, :, 0] - full[:, :, :, 1]).mean(-1)
        effect = (gaps[:, 0] - gaps[:, 1]).mean(0)
        panel = wide["result"]["primary"]
        np.testing.assert_allclose(
            effect, [panel[k]["effect"]["mean"] for k in ("full", "pair")]
        )
        interaction = float(effect[0] - effect[1])
        assert abs(interaction - panel["interaction"]["mean"]) < 1e-9
        rows[m] = dict(
            released_order=table,
            one_label_gap=one,
            full_gap=float(effect[0]),
            reduced_gap=float(effect[1]),
            interaction=interaction,
            interval=panel["interaction"]["joint"],
            full_order_mean_gain=pct(full[:, 1, 0] - full[:, 0, 0]),
        )
    return rows


def replay(path, ref, p, scheme):
    """Extra cross-check from the saved draws, if reconstructed locally."""
    assert digest(path.read_bytes()) == ref["measurement"]
    with np.load(path, allow_pickle=False) as a:
        ctrl = a[scheme + "_control"][:, 1]
        raw = a[scheme + "_raw"][:, 1]
        k = a[scheme + "_choice"]
        fresh = a[scheme + "_fresh"]
        curves = np.array(p["scores"])
        assert (
            k.shape
            == ctrl.shape
            == raw.shape
            == fresh.shape
            == (ref["shared" if scheme == "natural" else scheme], 13)
        )
        np.testing.assert_allclose(fresh, curves[np.arange(13), k], atol=1e-12)
        np.testing.assert_allclose(
            ctrl.mean(0), p["primary"]["maximum"]["metrics"][scheme]["metric"]
        )
        np.testing.assert_allclose(
            fresh.mean(0), p["consequences"][scheme]["fresh_accuracy"]
        )
        np.testing.assert_allclose(
            raw.mean(0), p["primary"]["maximum"]["metrics"][scheme]["raw_average"]
        )


def ppe(raw):
    x = read("matching/curves/summary")
    assert x["metrics"] == ["loss", "maximum", "endpoint"] and x["n"] == 2555
    assert len(x["models"]) == 13 and len(x["tasks"]) == 5
    # Two order laws, two score definitions, 5 tasks, all model pairs.
    # Use the sum of the two MC SEs as an upper bound irrespective of covariance.
    # This is a large-sample check on Monte Carlo error only.
    total = 2 * 2 * 5 * 78
    z = NormalDist().inv_cdf(1 - 0.025 / total)
    out = {}
    for task in x["tasks"]:
        key = f"matching/curves/study/{task}"
        ref = read(key)
        assert inputs[f"results/v4/{key}.json"] == x["inputs"][task]
        assert ref["shared"] == 100000 and ref["independent"] == 10000
        p = x["panels"][task]
        curve = np.array(p["scores"])
        assert curve.shape == (13, 32)
        fixed = curve.max(1)
        np.testing.assert_allclose(curve[:, 0], curve[0, 0], rtol=0, atol=1e-10)
        assert np.array_equal(curve.argmax(1) + 1, p["at"])
        assert all(
            not p["primary"][q]["change"]["natural"]["change"] for q in x["metrics"]
        )
        t = dict(
            n=ref["n"],
            best_k=p["at"],
            fixed=(100 * fixed).tolist(),
            released=(100 * np.array(p["archive"]["archive"][1])).tolist(),
        )
        for scheme in ("natural", "independent"):
            if raw:
                replay(
                    ROOT / f".bench/oral/ppe/curves/study/{task}.npz", ref, p, scheme
                )
            a = p["primary"]["maximum"]["metrics"][scheme]
            b = p["consequences"][scheme]
            peak = np.array(a["metric"])
            reuse = np.array(b["fresh_accuracy"])
            assert (peak >= fixed - 1e-10).all() and (fixed >= reuse - 1e-10).all()
            np.testing.assert_allclose(peak - reuse, b["inflation"])
            pairs = []
            for i, j in combinations(range(13), 2):
                first, second = peak[i] - peak[j], reuse[i] - reuse[j]
                if first * second >= 0:
                    continue
                se = [s[i] + s[j] for s in (a["se"], b["fresh_se"])]
                pairs.append(
                    dict(
                        models=[i, j],
                        peak_pp=100 * first,
                        repeat_pp=100 * second,
                        mc_halfwidth_pp=[100 * z * v for v in se],
                        clear=bool(abs(first) > z * se[0] and abs(second) > z * se[1]),
                    )
                )
            t[scheme] = dict(
                peak=(100 * peak).tolist(),
                fresh=(100 * reuse).tolist(),
                median_drop=float(100 * np.median(peak - reuse)),
                pairs=pairs,
                clear=sum(row["clear"] for row in pairs),
                leaders=[int(q.argmax()) for q in (peak, fixed, reuse)],
            )
        out[task] = t
    return dict(models=x["models"], mc_checks=total, critical=z, tasks=out)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--raw",
        action="store_true",
        help="also check 100,000 shared and 10,000 independent draws per task",
    )
    cli.add_argument("--write", action="store_true")
    opt = cli.parse_args()
    stats = dict(genselect=genselect(), ppe=ppe(opt.raw), source_hashes=inputs)

    # Remove uninformative platform-dependent tails.
    def clean(y):
        if isinstance(y, float):
            return round(y, 8) + 0.0
        if isinstance(y, dict):
            return {k: clean(v) for k, v in y.items()}
        if isinstance(y, list):
            return [clean(v) for v in y]
        return y

    output = json.dumps(clean(stats), indent=2, sort_keys=True, allow_nan=False) + "\n"
    target = HERE / "practice.json"
    if opt.write:
        target.write_text(output)
    assert target.read_text() == output
    print(
        "Checked",
        len(inputs),
        "inputs, two writers and 65 reward-model/task combinations.",
    )


if __name__ == "__main__":
    main()
