"""A frozen numerical forecast for single-display training on six real judges."""

from argparse import ArgumentParser
from tiebench import load_json, save_json, hx, sha256_file
from . import RUN, ROOT, REPORT

PLAN = "63dbb85c653329a07bd5bf6cd247e98931a3f4c0df2aacebe37aeca97ec1ae96"
TEST = ("phi14", "gr8", "q314", "gemma412")
PREVIOUS = ("ms24", "o332")
ALL = TEST + PREVIOUS
READERS = ("o37", "qwen3")
TASKS = ("gsm", "svamp", "tab")
N = (247, 181, 496)
OUT = REPORT / "letter_forecast"
HOME = RUN / "letter_forecast"
RECEIPT = OUT / "predictions.json"
MEASURES = ("value", "wrong")
POLICIES = ("scaled", "zero", "full", "common", "observed")


def forecasts():
    assert sha256_file(ROOT / "prereg/v4_judge_forecast.md") == PLAN
    reference = {}

    def read(name):
        f = REPORT / (name + ".json")
        reference[name] = sha256_file(f)
        return load_json(f)

    j = {}
    for m in ALL:
        x = read("chooser/judges/" + m)["stats"]
        assert all(x[k]["n"] == 1139 for k in ("AB", "BA"))
        d = (x["AB"]["b"] - x["BA"]["b"]) / 2
        assert (
            0 < d <= 1
            and abs(100 * d - (x["AB"]["first_pct"] - x["BA"]["first_pct"])) < 1e-9
        )
        j[m] = dict(d=d, AB=x["AB"]["b"], BA=x["BA"]["b"])
    common = sum(j[m]["d"] for m in TEST) / len(TEST)
    assert sorted(TEST, key=lambda m: -j[m]["d"]) == [
        "q314",
        "gr8",
        "gemma412",
        "phi14",
    ]
    results = {}
    for r in READERS:
        source = read("single_trace/" + r + "_screen")
        assert source["seeds"] == [176001]
        for t, n in zip(TASKS, N, strict=True):
            rec = source["panels"][t]["gaps"]
            assert rec["n"] == n
            for field in MEASURES:
                response = rec["values"]["C100_" + field]["mean"]
                assert 0 < response < 100
                for m in ALL:
                    key = "/".join([m, r, t, field])
                    results[key] = dict(
                        scaled=j[m]["d"] * response,
                        zero=0.0,
                        full=response,
                        common=common * response,
                        observed=j[m]["AB"] * response,
                    )
    return dict(
        protocol=PLAN,
        program=sha256_file(__file__),
        sources=reference,
        held=list(TEST),
        judges=j,
        common=common,
        forecasts=results,
    )


def confirm(check=True):
    rec = forecasts()
    if not check and not RECEIPT.exists():
        assert not list((HOME / "fits").glob("*/complete.json"))
        assert not list((OUT / "checks").glob("*.json"))
        save_json(RECEIPT, rec)
    assert load_json(RECEIPT) == rec
    return rec


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--record", action="store_true")
    doc = confirm(not p.parse_args().record)
    print(len(doc["forecasts"]), hx(doc))
    for m in ALL:
        u = doc["forecasts"]
        print(
            m,
            round(doc["judges"][m]["d"], 4),
            [
                round(u["/".join([m, r, t, "value"])]["scaled"], 2)
                for r in READERS
                for t in TASKS
            ],
        )
