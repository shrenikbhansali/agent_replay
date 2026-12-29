"""Verify the letter by order comparison using only the binary grades."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import order_letter_metrics as m


def verify():
    home = Path(__file__).resolve().parent
    sums = dict()
    for row in (home / "SHA256SUMS").read_text().splitlines():
        h, name = row.split("  ", 1)
        assert Path(name).name == name and name not in sums
        assert sha256((home / name).read_bytes()).hexdigest() == h
        sums[name] = h
    assert set(sums) == {
        "ORDER.md",
        "pairing.py",
        "order_check.py",
        "order_letter_metrics.py",
        "forecast_metrics.py",
        "forecasts.json",
        "outcomes.npz",
    }
    doc = json.loads((home / "forecasts.json").read_text())
    assert list(m.JUDGES[2:]) == doc["held"]
    with np.load(home / "outcomes.npz", allow_pickle=False) as z:
        c = {t: z[t] for t in m.N}
        full = {t: z[t + "_full"] for t in m.N}
        assert len(z.files) == 6
    return c, full, doc


def main():
    parser = ArgumentParser()
    parser.add_argument("--write", type=Path)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    c, f, p = verify()
    report = m.report(c, f, p, b=100 if args.fast else 10000)
    print("Paired fits", report["fits"])
    for key, group in report["groups"].items():
        print(key)
        for e in m.ENDPOINTS:
            print(
                e,
                *[
                    str(k) + "=" + str(round(group[e][k]["mean"], 2))
                    for k in (
                        "S",
                        "X",
                        "F",
                        "interaction",
                        "abs_S",
                        "abs_F",
                        "reduction",
                        "half",
                    )
                ],
            )
        print("accuracy change", *[round(group["gain"][k]["mean"], 2) for k in m.ARMS])
    if not args.fast:
        print(report["decision"])
    else:
        print("Fast run. Use point values only.")
    if args.write:
        args.write.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
