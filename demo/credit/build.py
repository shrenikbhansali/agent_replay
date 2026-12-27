"""Export the results as one offline, grade-only interactive explainer.

With --csv, construct the same analysis on a new paired writer evaluation.
No question, response, file name, seed, group or source ID is exported.
"""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiebench.check_joint import validate, SUPPORT
from tiebench import joint

SOURCE = ROOT / "results/v4/joint_information.json"
LEVELS = ("margins", "triples", "joint_solo", "pairwise")
INPUTS = ("x_pass", "y_pass", "first_solo", "first_xy", "first_yx", "last_solo", "last_xy", "last_yx")
HEADERS = ("id", "rep", *INPUTS)
NAMES = {"bird": "BIRD", "lcb": "LiveCodeBench", "tab": "TabMWP"}
MODELS = {"qwen3": "Qwen3-8B", "o37": "OLMo 3 7B"}
SOLVERS = {
    "bird": ("Qwen3-8B", "Mistral Small 24B", "OLMo 3 7B"),
    "lcb": ("OLMo 3 7B", "OLMo 3.1 32B", "Phi-4"),
    "tab": ("Phi-4", None, "Granite 8B"),
}


def combine(tables):
    return [sum(t.get(i, 0) for t in tables) for i in SUPPORT]


def summarize(parts):
    """The endpoint preserves the requested statistics separately by stratum."""
    total = combine([p["observed"] for p in parts])
    assert sum(total) == sum(p["n"] for p in parts)
    display = {}
    for k in LEVELS:
        scenarios = []
        for i in (0, 1):
            chosen = []
            for p in parts:
                minimum, maximum = p["bounds"][k]["positive"]
                h = p["proofs"][k]["positive"][i]
                alternate = p["proofs"][k]["net"][1]
                # Where endpoints tie, show a table with fewer reverse events.
                if alternate.get("110110", 0) == (minimum, maximum)[i] and alternate.get(
                    "101101", 0
                ) < h.get("101101", 0):
                    h = alternate
                assert h.get("110110", 0) == (minimum, maximum)[i]
                chosen.append(h)
            v = combine(chosen)
            assert sum(v) == sum(total) and v[joint.POS] == sum(
                p["bounds"][k]["positive"][i] for p in parts
            )
            scenarios.append(v)
        display[k] = {
            "ends": scenarios,
            "net": [sum(p["bounds"][k]["net"][i] for p in parts) for i in (0, 1)],
        }
    return dict(actual=total, logs=display)


def publication():
    data = json.loads(SOURCE.read_text())
    count, _, _ = validate(data)
    assert count == 3024
    out = []
    for t, label in NAMES.items():
        for m, reader in MODELS.items():
            panel = data["panels"][f"{t}_{m}"]
            for line, rec in panel["results"].items():
                a, b, c = SOLVERS[t]
                tr = line == "upg"
                out.append(
                    dict(
                        label=" · ".join(
                            [label, reader] + (["Replacement" if tr else "Original"] if b else [])
                        ),
                        task=label,
                        reader=reader,
                        pair=[b if tr else a, c],
                        observations=rec["n"],
                        seeds=len(panel["history"]),
                        questions=rec["conflict"],
                        **summarize(rec["parts"]),
                    )
                )
    return dict(sha=sha256(SOURCE.read_bytes()).hexdigest(), panels=out)


def user_data(path):
    data = defaultdict(list)
    questions = defaultdict(dict)
    total = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if sorted(reader.fieldnames or []) != sorted(HEADERS):
            raise ValueError("CSV columns must be " + ", ".join(HEADERS))
        for i, row in enumerate(reader, start=2):
            if (
                None in row
                or any(row[k] is None for k in HEADERS)
                or not row["id"].strip()
                or not row["rep"].strip()
                or any(row[k] not in ("0", "1") for k in INPUTS)
            ):
                raise ValueError(f"Invalid fields on CSV line {i}")
            q, s = row["id"].strip(), row["rep"].strip()
            if q in questions[s]:
                raise ValueError(f"Duplicate within fit on CSV line {i}")
            x, y, f, u, v, l, w, z = [int(row[k]) for k in INPUTS]
            questions[s][q] = (x, y)
            total += 1
            if x == y:
                continue
            data[s, x].append([f, u, v, l, z, w] if x else [f, v, u, l, w, z])
    if not data:
        raise ValueError("No conflict between a passing and a failing proposal.")
    ref = next(iter(questions.values()))
    if not all(x == ref for x in questions.values()):
        raise ValueError("Every fit must cover the same questions and identical proposal grades.")
    parts = []
    for rows in data.values():
        hist = joint.encode(rows)
        item = dict(n=len(rows), observed=joint.sparse(hist), bounds={}, proofs={})
        for k in LEVELS:
            item["bounds"][k], item["proofs"][k] = joint.optimize(hist, k)
        parts.append(item)
    return dict(
        sha=None,
        panels=[
            dict(
                label="Imported grades",
                task="Imported grades",
                reader=None,
                pair=None,
                observations=total,
                seeds=len(questions),
                questions=sum(x != y for x, y in ref.values()),
                **summarize(parts),
            )
        ],
    )


def render(data):
    template = (HERE / "explore.template").read_text()
    assert template.count("REPLACE_WITH_DATA") == 1
    blob = json.dumps(data, separators=(",", ":"), sort_keys=True).replace("<", "\\u003c")
    return template.replace("REPLACE_WITH_DATA", blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    default = HERE / "index.html"
    if a.csv and (not a.output or a.output.resolve() == default):
        parser.error("Use --output report.html for an imported bank.")
    path = a.output if a.output else default
    if a.csv and (path.resolve() == a.csv.resolve() or path.suffix.lower() != ".html"):
        parser.error("Write a separate .html file.")
    data = user_data(a.csv) if a.csv else publication()
    output = render(data)
    if a.check:
        assert path.read_text() == output, "Stale output"
    else:
        path.write_text(output)
    print("Verified" if a.check else "Wrote", path, len(data["panels"]), "panels")
    for record in data["panels"]:
        t = record["actual"]
        print(
            record["label"],
            "conflict observations",
            sum(t),
            "crossovers",
            t[joint.POS],
            "reverse",
            t[joint.REV],
        )


if __name__ == "__main__":
    main()
