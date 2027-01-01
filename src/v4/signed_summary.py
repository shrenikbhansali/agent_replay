"""Combine only complete analysis families, keeping pilot and development evidence separate."""

import argparse
from statistics import mean
import os
from tiebench import load_json, save_json, sha256_file, hx
from . import signed_report as s, signed_forecast as f

SIGNS = {"o332": 1, "ms24": -1}
CONTROL = {"slope": 1, "excess": 1, "negative": -1}


def signed(interval, direction):
    assert direction in (-1, 1) and interval[0] <= interval[1]
    return min(direction * x for x in interval) > 0


def summarize(cell, prediction, n, direction):
    raw = cell["logged"]
    observed = raw["pp"]
    pred = mean(prediction["by_seed_prediction_pp"][:n])
    residual = cell["residual"]["both90"]
    assert len(raw["by_seed"]) == n and raw["family"] == 4
    assert len(cell["residual"]["by_seed"]) == min(n, 10)
    assert (
        max(
            abs(x - y - z)
            for x, y, z in zip(
                cell["logged_matched"]["by_seed"],
                cell["residual"]["by_seed"],
                cell["rate"]["by_seed"],
                strict=True,
            )
        )
        < 1e-8
    )
    out = dict(
        observed=observed,
        adjusted=raw["adjusted"],
        predicted=pred,
        observed_minus_forecast=observed - pred,
        absolute_error=abs(observed - pred),
        # Conditional on the historical calibration and realized assignments.
        shifted_interval=[z - pred for z in raw["adjusted"]],
        sign=signed(raw["adjusted"], direction),
        residual90=residual,
        residual_equivalent=residual[0] > -4 and residual[1] < 4,
        keep_absolute=cell["absolute"]["pp"],
        keep_adjusted=cell["absolute"]["adjusted"],
        components=raw["components"],
    )
    c = raw["components"]
    out["misleading_direction"] = (
        direction * c["bad_wrong"] > 0 and direction * c["bad_correct"] < 0
    )
    out["flag_format_or_unaided"] = any(
        abs(c[k]) > 2 for k in ("bad_valid", "good_valid", "no_valid", "no_correct")
    )
    if "upgrade" in cell:
        u = cell["upgrade"]
        out["substitution"] = dict(
            pp=u["pp"],
            adjusted=u["adjusted"],
            material_sign=abs(u["pp"]) >= 2 and signed(u["adjusted"], direction),
        )
    return out


def combine(mode):
    transfer = mode == "transfer"
    n = 20 if transfer else 5
    forecasts = load_json(f.OUT / "forecast.json")
    assert f.predict() == forecasts
    provenance = {}
    cells = {}
    curves = {}
    direct = []
    baseline = []
    flags = []
    for r in s.d.READERS:
        for teacher in (*SIGNS, "common"):
            key = r + "-" + teacher
            path = s.a.HOME / (key + "-" + mode + ".json")
            obj = load_json(path)
            assert (obj["reader"], obj["source"], obj["mode"]) == (r, teacher, mode)
            assert obj["protocol"] == sha256_file(s.a.PLAN)
            assert obj["analysis"] == sha256_file(s.__file__)
            assert set(obj["jobs"]) == set(s.a.ARMS[teacher])
            for arm, stamps in obj["jobs"].items():
                assert len(stamps) == min(n, len(s.a.seeds(teacher, arm)))
                assert len({rec["fit"] for rec in stamps}) == len(stamps)
            provenance[key] = sha256_file(path)
            if transfer:
                assert obj["bank"] == hx(load_json(f.OUT / (r + ".json")))
                assert sorted(obj["sample"].values()) == [256] * 4
                flags.append(obj["minimum_met"])
                direct.extend(
                    v["broad"]["macro"]["direct_upgrade"]
                    for v in obj["absolute"].values()
                )
            est = obj["estimates"]
            if teacher == "common":
                curve = {
                    arm: v["conflicts"]["macro"]["primary"]
                    for arm, v in obj["absolute"].items()
                }
                checks = {
                    k: dict(
                        pp=est[k]["pp"],
                        adjusted=est[k]["adjusted"],
                        sign=signed(est[k]["adjusted"], direction),
                    )
                    for k, direction in CONTROL.items()
                }
                curves[r] = dict(curve=curve, checks=checks)
                continue
            cells[key] = summarize(est, forecasts[r][teacher], n, SIGNS[teacher])
            baseline.append(abs(forecasts[r]["prior_pp"] - cells[key]["observed"]))
    assert len(cells) == 4 and len(curves) == 2
    if transfer:
        assert min(direct) == max(direct) and len(set(flags)) == 1
    mae = mean(x["absolute_error"] for x in cells.values())
    zero = mean(abs(x["observed"]) for x in cells.values())
    repeat = mean(baseline)
    signed_ok = all(x["sign"] for x in cells.values())
    control_ok = all(
        x["sign"] for row in curves.values() for x in row["checks"].values()
    )
    eligible = transfer and all(flags)
    return dict(
        mode=mode,
        reports=provenance,
        program=sha256_file(__file__),
        forecast=sha256_file(f.OUT / "forecast.json"),
        cells=cells,
        controlled=curves,
        primary_eligible=eligible,
        signed_criterion=eligible and signed_ok,
        controlled_criterion=eligible and control_ok,
        mae=mae,
        mae_zero=zero,
        mae_repeat=repeat,
        magnitude_criterion=eligible
        and signed_ok
        and max(x["absolute_error"] for x in cells.values()) <= 4
        and mae < min(zero, repeat),
        direct_adviser_delta=direct[0] if transfer else None,
        adviser_upgrade_eligible=eligible and direct[0] >= 2,
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("development", "transfer"))
    mode = p.parse_args().mode
    save_json(s.a.HOME / f"summary-{mode}.json", combine(mode))
