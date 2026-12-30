"""Calibrate on D0 development scores only. No downstream data."""

from pathlib import Path
import re
import json
import numpy as np
from tiebench import sha256_file, hx
from . import recognition_summary as d
from . import recognition_score as s
from .recognition_proposals import HOME, put
from . import ROOT


def collect():
    prior = HOME / "ties.json"
    ties = json.loads(prior.read_bytes())
    table = {}
    for bank in (1, 2):
        gold, _, form = d.grades(bank, "train")
        data = [s.verified(bank, "train", k) for k in d.GEN]
        complete = {
            r["id"]
            for r in s.questions("train")
            if all(gold[r["id"], g, 0] and all(form[r["id"], g, 0][:2]) for g in d.GEN)
            and len(
                {re.sub(r"\s+", "", x[r["id"], 0]["text"]).casefold() for x in data}
            )
            == 2
        }
        for key in s.TEACHERS:
            choices = s.read(bank, key)
            crossed = [u for (u,), m in choices.items() if len(m) == 4]
            selected = sorted(set(crossed) & complete)
            n = ties["banks"][str(bank)][key]["both_distinct_finished"]["crossed"]["n"]
            assert len(selected) == n == (108 if bank == 1 else 139)
            blind = sorted(crossed, key=lambda u: hx(["offset", bank, u]))[:n]
            pools = dict(ties=selected, blind=blind, all_train=[u for (u,) in choices])
            teacher = table.setdefault(key, {})
            for kind, ids in pools.items():
                v = [(choices[u,][0] + choices[u,][1]) / 2 for u in ids]
                r = teacher.setdefault(kind, dict(banks=[]))
                r["banks"].append(
                    dict(
                        n=len(v),
                        median=float(np.median(v)),
                        quartiles=np.quantile(v, [0.25, 0.75]).tolist(),
                    )
                )
                r["offset"] = float(np.mean([x["median"] for x in r["banks"]]))
    return dict(
        script=sha256_file(Path(__file__)),
        ties=sha256_file(prior),
        spec=sha256_file(ROOT / "prereg/v4_recognition_offset.md"),
        models=table,
    )


if __name__ == "__main__":
    results = collect()
    put(HOME / "offset.json", results)
    for key, items in results["models"].items():
        print(key, {m: v["offset"] for m, v in items.items()})
