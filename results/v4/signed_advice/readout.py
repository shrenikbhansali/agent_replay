"""Extract only aggregate estimates from the completed ICE graders, from the repository root."""

import hashlib
import json
from pathlib import Path

ROOT = Path("runs/v4/signed_advice")
HERE = Path(__file__).resolve().parent
STUDENTS = ("qwen3", "o37")
TEACHERS = ("o332", "ms24")
METRICS = "primary bad_wrong good_wrong bad_correct good_correct no_correct bad_valid good_valid full_trace para random_accuracy".split()


def readout():
    hashes = {}

    def load(name):
        raw = (ROOT / (name + ".json")).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def select(data, keys):
        return {k: data[k] for k in keys if k in data}

    def estimate(row):
        return select(row, ("pp", "adjusted", "by_seed", "by_task"))

    def absolute(panel):
        return {k: select(v["macro"], METRICS) for k, v in panel["absolute"].items()}

    result = {"sha256": hashes, "matched": {}, "tables": {}, "line": {}}
    for mode in ("development", "transfer"):
        summary = load("summary-" + mode)
        for name, expected in summary["reports"].items():
            load(name + "-" + mode)
            assert hashes[name + "-" + mode] == expected
        result[mode] = summary
    tables = load("tables/report")
    for student in STUDENTS:
        match = load("matched/" + student)
        result["matched"][student] = {
            "absolute": absolute(match),
            "ordering": estimate(match["estimates"]["primary"]),
            "relative": {k: estimate(v) for k, v in match["relative"].items()},
        }
        for teacher in TEACHERS:
            panel = tables[student][teacher]
            main = panel["affected"]
            result["tables"][student + "-" + teacher] = {
                "difference": estimate(main["difference"]),
                "edited_pair": estimate(main["edited_pair"]),
                "hidden": estimate(panel["hidden"]["difference"]),
                "rule_correct": {
                    k: main[k]["macro"]["rule_correct"] for k in ("keep", "redraw")
                },
            }
        for source in (*TEACHERS, "matched", "common"):
            key = student + "-" + source
            report = load("line/" + key)
            assert (
                report["exploratory"]
                and report["reader"] == student
                and report["source"] == source
            )
            result["line"][key] = {}
            for cohort in ("all_lines", "new_only"):
                panel = report[cohort]
                result["line"][key][cohort] = {
                    "absolute": absolute(panel),
                    "contrasts": {
                        k: estimate(v) for k, v in panel["contrasts"].items()
                    },
                }
    return result


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 5) if isinstance(x, float) else x


if __name__ == "__main__":
    (HERE / "readout.json").write_text(
        json.dumps(rounded(readout()), indent=2, sort_keys=True) + "\n"
    )
