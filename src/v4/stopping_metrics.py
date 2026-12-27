"""Auditable outcome definitions. Positive signs are Higher minus Min."""

from decimal import Decimal
import re

import numpy as np

# The lax readout follows the final numeral, even in malformed prose. The second
# readout accepts only the stipulated marker on a complete line.
NUM = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
LAST = re.compile(NUM)
FINAL = re.compile(rf"####\s*\$?\s*({NUM})\.?", re.ASCII)


def numeric(text):
    matches = LAST.findall(text)
    line = text.strip().splitlines()[-1] if text.strip() else ""
    exact = FINAL.fullmatch(line.strip())

    def value(num):
        return Decimal(num.replace(",", ""))

    return (value(matches[-1]) if matches else None, value(exact.group(1)) if exact else None)


def grade_gsm(text, expected):
    a, b = numeric(text)
    goal = Decimal(expected)
    return a, dict(
        acc=100.0 * (a == goal),
        strict=100.0 * (b == goal),
        parsed=100.0 * (a is not None),
        strict_format=100.0 * (b is not None),
    )


def grade_ifeval(text, row, judge):
    ok, values = judge(row["key"], text)
    assert len(values) == row["ni"] and ok == all(values)
    meta = dict(acc=100.0 * ok, complete=float(sum(values)))
    for direction in ("lower", "upper"):
        idx = row[direction]
        meta[direction + "_met"] = float(sum(values[i] for i in idx))
    return tuple(values), meta


def totals(values, rows, which):
    # Full prompt and micro-instruction rates must keep different denominators.
    assert len(rows) == len(which) == len(values["acc"]) and which.any()
    report = {
        k: float(np.mean(v[which]))
        for k, v in values.items()
        if k not in ("lower_met", "upper_met", "complete")
    }
    report["n"] = int(which.sum())
    if "complete" in values:
        n = [row for row, keep in zip(rows, which, strict=True) if keep]
        report["instruction_count"] = sum(row["ni"] for row in n)
        report["instruction_rate"] = (
            100.0 * float(values["complete"][which].sum()) / report["instruction_count"]
        )
        for direction in ("lower", "upper"):
            qmask = which & np.array([bool(r[direction]) for r in rows])
            count = sum(len(r[direction]) for r in n)
            report[direction] = dict(
                prompts=int(qmask.sum()),
                requests=count,
                prompt_pass=float(values["acc"][qmask].mean()) if count else None,
                instruction_pass=100.0 * float(values[direction + "_met"][which].sum()) / count
                if count
                else None,
            )
    return report


def factorial(mm, mh, hm, hh):
    """A symmetric additive decomposition. First key is always the writer."""
    stop = ((mh - mm) + (hh - hm)) / 2
    word = ((hm - mm) + (hh - mh)) / 2
    assert np.allclose(stop + word, hh - mm)
    return dict(
        stop=stop, word=word, total=hh - mm, dominance=stop - word, interaction=(hh - hm) - (mh - mm)
    )


def retained(rows):
    return ~np.array([r["seen"] for r in rows], dtype=bool)


def difference(a, b, rows):
    assert len(a["acc"]) == len(b["acc"]) == len(rows)
    out = {}
    keep = retained(rows)
    for key in ("acc", "length", "empty", "cap", "strict"):
        if key in a:
            out[key] = (a[key] - b[key], keep)
    out["gained"] = (100.0 * (a["acc"] > b["acc"]), keep)
    out["lost"] = (100.0 * (a["acc"] < b["acc"]), keep)
    if "complete" in a:
        for x in ("lower", "upper"):
            out["strict_" + x] = (a["acc"] - b["acc"], keep & np.array([bool(r[x]) for r in rows]))
    return out


def model_contrasts(tables, rows):
    out = difference(tables["hn"], tables["mn"], rows)
    keep = retained(rows)
    for key in ("acc", "length"):
        vals = factorial(*(tables[arm][key] for arm in ("mm", "mh", "hm", "hh")))
        for rel, effect in vals.items():
            out[key + "_" + rel] = (effect, keep)
        out[key + "_higher_veto"] = (tables["hv"][key] - tables["hh"][key], keep)
        out[key + "_min_veto"] = (tables["mv"][key] - tables["mm"][key], keep)
    return out


def numerical(reader):
    """Check native vs teacher on means over *all* paired seeds, separately by arm."""
    record = {}
    for x in ("h", "m"):
        joint = [t["panels"][x + "n"]["eligible"] for t in reader]
        teacher = [t["panels"][x + x]["eligible"] for t in reader]

        def delta(field):
            return float(np.mean([v[field] - u[field] for u, v in zip(joint, teacher, strict=True)]))

        n = float(np.mean([u["length"] for u in joint]))
        dl = delta("length")
        rel = 100.0 * abs(dl) / n if n else 0.0 if dl == 0 else None
        a = delta("acc")
        record[x] = dict(
            acc=a, length=dl, relative=rel, valid=abs(a) <= 1.0 and rel is not None and rel <= 5.0
        )
    return dict(arms=record, valid=all(z["valid"] for z in record.values()))


def evidence(boot, valid):
    def positive(key):
        row = boot[key]
        return len(row["per_fit"]) == 3 and min(row["per_fit"]) > 0 and row["ci9875"][0] > 0

    return dict(
        longer=positive("length"),
        better=positive("acc"),
        stop=valid and positive("length_stop"),
        predominant=valid
        and positive("length")
        and positive("length_stop")
        and positive("length_dominance"),
    )
