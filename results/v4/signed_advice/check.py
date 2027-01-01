"""Verify the launch counts and gates using only versioned aggregate files."""

from pathlib import Path
from statistics import mean
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def data(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def hx(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def digest(filename):
    return hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()


def check():
    book = data("enrollment")
    assert book["assignment"] == digest("src/v4/signed_advice.py")
    assert book["protocol"] == digest("prereg/v4_signed_advice.md")
    paired = data("paired_teachers")
    assert paired["program"] == digest("src/v4/same_acceptance.py")
    assert paired["plan"] == digest("prereg/v4_same_acceptance.md")
    fits = 0
    for reader in ("o37", "qwen3"):
        forecasts = data("forecast")[reader]
        for src in ("o332", "ms24", "common", "matched"):
            rows = (
                paired[reader]["book"]
                if src == "matched"
                else book["packs"][reader][src]
            )
            for block in rows.values():
                fits += len(block)
                for field in ("targets", "displays", "steps"):
                    assert len({a[field] for a in block.values()}) == 1
            if src in ("o332", "ms24"):
                rates = [
                    b["keep"]["counts"]["right_exposed"] / b["keep"]["counts"]["used"]
                    for b in rows.values()
                ]
                assert len(rates) == 20
                assert math.isclose(
                    forecasts[src]["predicted_pp"],
                    forecasts["slope"] * (mean(rates) - 0.5),
                )
            if src == "matched":
                for block in rows.values():
                    x, y, z = [block[k]["counts"] for k in ("o332", "ms24", "fair")]
                    assert x["helpful"] - y["helpful"] == x["different"]
                    assert x["used"] == y["used"] == 2 * z["helpful"]
    assert fits == 440
    bank = data("bank")
    lines = data("lines")
    assert lines["source"] == digest("src/v4/signed_line.py") and lines["prior"] == hx(
        bank
    )
    assert lines["protocol"] == digest("prereg/v4_advice_line.md")
    assert bank["program"] == digest("src/v4/signed_data.py")
    assert [bank["primary_n"][k] for k in ("word", "table", "math")] == [2, 23, 1]
    assert (
        not bank["minimum_met"]
        and sum(x["n"] for x in bank["splits"].values()) == 10529
    )
    assert all(
        bank["splits"][k]["conflicts"] == v["original"]
        for k, v in lines["counts"].items()
    )
    assert [
        sum(x[k] for x in lines["counts"].values())
        for k in ("legal", "first_line", "new")
    ] == [3955, 526, 500]
    record = data("adviser_change")
    assert record["program"] == digest("src/v4/signed_substitution.py")
    assert hx(bank) == record["bank"]
    assert all(hx(data(k + "-adviser")) == v for k, v in record["advisers"].items())
    for field, num in record["counts"].items():
        assert num == sum(d.get(field, 0) for d in record["by_source"].values())
    c = record["counts"]
    assert (
        c["n"] == 1024 and c["direct32"] - c["direct7"] == c["gains"] - c["losses"] == 8
    )
    assert (
        record["direct_delta"] == 100 * 8 / c["n"] and not record["upgrade_floor_met"]
    )
    pilot = data("tables")
    assert pilot["n"] == 930 and pilot["source"] == digest("src/v4/signed_tables.py")
    for r in ("o37", "qwen3"):
        extended = data("extended-" + r)
        assert extended["original"] == digest(
            "results/v4/signed_advice/table_baselines.json"
        )
        assert extended["bank"] == hx(pilot) and extended["n"] == 1038
    print(
        f"{fits} fits enrolled. Both transfer coverage and adviser improvement gates missed."
    )


if __name__ == "__main__":
    check()
