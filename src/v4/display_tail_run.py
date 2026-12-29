"""Check the six fixed-display bootstrap tails without a finite bootstrap simulation."""

from argparse import ArgumentParser
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import ROOT, display_tail as calc, fixed_report as r

LOCK = "736f3d742ea5fd2e1673a9b0b2ee7d339dfe84a5152a0aaf3940d0bbe60d3f28"


def run(m, verify):
    assert sha256_file(ROOT / "prereg/v4_display_tail.md") == LOCK
    calc.brute()
    source = r.ref.TARGET / ("fixed_one_" + m + "_3.json")
    doc = load_json(source)
    assert doc["program"] == sha256_file(r.__file__) and doc["formula"] == sha256_file(
        r.fixed.__file__
    )
    tables, masks, ids, refs = r.ref.read("one", m, 3)
    pre = r.ref.TARGET / ("one_" + m + "_3.json")
    assert doc["joint"] == sha256_file(pre) and load_json(pre)["sources"] == refs
    arms = r.ref.RECIPES["one"][2]
    panels = {}
    for t, table in tables.items():
        quant = {
            a: {k: np.rint(x * 65535) / 65535 for k, x in z.items()}
            for a, z in table.items()
        }
        y = r.fixed.measure(quant, arms)["lower"] * 100
        z = doc["panels"][t]["display"]["values"]["lower"]
        assert np.allclose(y.mean(1), z["fits"], rtol=0, atol=1e-8)
        result = [calc.percentiles(y, h) for h in (0.04, 0.02)]
        for key in ("low", "high", "median"):
            assert abs(result[0][key]["value"] - result[1][key]["value"]) <= 0.03 + 1e-8
        panels[t] = dict(observed=z, grid=result)
        print(
            m,
            t,
            z["joint"],
            [s["low"]["range"] for s in result],
            result[1]["zero_cdf"],
            flush=True,
        )
    out = dict(
        plan=LOCK,
        source=sha256_file(source),
        program=sha256_file(__file__),
        method=sha256_file(calc.__file__),
        reader=m,
        panels=panels,
    )
    dest = r.ref.TARGET / ("bootstrap_" + m + ".json")
    if not verify and not dest.exists():
        save_json(dest, out)
    assert load_json(dest) == out


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("m", choices=("o37", "qwen3"))
    a.add_argument("--verify", action="store_true")
    run(**vars(a.parse_args()))
