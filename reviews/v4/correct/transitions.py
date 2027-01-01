"""Post-review check of Table 12. Reads private grades and emits aggregates only."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GRADED = ROOT / "runs/v4/decode_exchange"
PUBLIC = ROOT / "results/v4/decode_exchange"
MODES = {"sql": ("bird", "spider"), "python": ("apps",)}
RULES = ("free", "proposal", "after")
STATES = ("00", "01", "10", "11")


def audit():
    tables = defaultdict(lambda: defaultdict(Counter))
    status = defaultdict(lambda: defaultdict(Counter))
    for mode, tasks in MODES.items():
        for model in ("qwen3", "o37"):
            for arm in ("oppF", "oppL"):
                for seed in (142701, 142702, 142703):
                    name = f"{mode}_{model}_{arm}_{seed}"
                    raw = (GRADED / name / "grades.json").read_bytes()
                    receipt = json.loads(
                        (PUBLIC / "checks" / (name + ".json")).read_bytes()
                    )
                    assert sha256(raw).hexdigest() == receipt["grades_sha"]
                    bank = json.loads(raw)
                    assert set(bank) == set(tasks)
                    for task, rows in bank.items():
                        panel = f"{task}_{model}"
                        report = json.loads(
                            (PUBLIC / f"{panel}_opp_3s.json").read_text()
                        )
                        grade = report["primary"]
                        assert grade == ("pass" if mode == "python" else "success")
                        ids = [row["id"] for row in rows["free0"]]
                        assert (
                            len(ids)
                            == len(set(ids))
                            == {"bird": 460, "spider": 305, "apps": 192}[task]
                        )
                        pairs = {}
                        for rule in RULES:
                            x, y = (rows[rule + post] for post in ("0", "1"))
                            assert ids == [r["id"] for r in x] == [r["id"] for r in y]
                            pairs[rule] = [
                                "".join(str(int(r[grade])) for r in pair)
                                for pair in zip(x, y, strict=True)
                            ]
                            status[panel][rule].update(r["status"] for r in x + y)
                        for rule in RULES[1:]:
                            changes = Counter(
                                zip(pairs["free"], pairs[rule], strict=True)
                            )
                            exp = report["results"][grade]["individual"][rule][arm]
                            assert (
                                sum(changes[s, s[::-1]] for s in ("01", "10"))
                                == exp["exchanged"]["each"][seed - 142701]
                            )
                            tables[panel][rule].update(changes)
                            tables["pooled"][rule].update(changes)
    values = {}
    for panel, tab in sorted(tables.items()):
        values[panel] = {}
        for rule, c in tab.items():
            n = sum(c.values())
            unequal = sum(v for (s, t), v in c.items() if s in ("01", "10"))
            swaps = sum(c[s, s[::-1]] for s in ("01", "10"))
            one = sum(
                v
                for (s, t), v in c.items()
                if sum(a != b for a, b in zip(s, t, strict=True)) == 1
            )
            values[panel][rule] = dict(
                n=n,
                unequal=unequal,
                swaps=swaps,
                one_grade_changed=one,
                matrix=[[c[s, t] for t in STATES] for s in STATES],
            )
    for rule, swaps in [("proposal", 6905), ("after", 357)]:
        row = values["pooled"][rule]
        assert (row["n"], row["unequal"], row["swaps"]) == (11484, 7002, swaps)
    return dict(
        states=STATES,
        meaning="Rows are free grade pairs. Columns are grade pairs after exchange at j (proposal) or j+1 (after). Bits give the two original display grades in stored order. 1 is success.",
        transitions=values,
        response_status_by_panel=status,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
