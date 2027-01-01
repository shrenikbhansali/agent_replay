"""Check public result provenance, key numeric identities, and the built manuscripts."""

import hashlib
import json
import re
from pathlib import Path
from math import isclose

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results/v4"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_reports():
    inputs = read(HERE / "inputs.json")
    for path, expected in inputs.items():
        assert digest(ROOT / path) == expected, path
    pairs, repeat = read(HERE / "paired.json"), read(HERE / "repeat.json")
    assert repeat["inputs"] == pairs["program"] == digest(HERE / "paired.py")
    assert repeat["script"] == digest(HERE / "repeat.py")
    print(f"Checked {len(inputs)} input files and both retrospective scripts")
    misses = []
    for reader, expected, excess in [("qwen3", 13.25, 4.23), ("o37", 14.06, 4.82)]:
        for t in ("bird", "spider", "apps"):
            d = read(RESULTS / "moving_boundary" / f"{t}_{reader}.json")
            assert (
                d["contrasts"]["low"]["gap"]["point"]
                < 0
                < d["contrasts"]["high"]["gap"]["point"]
            )
            if not d["criteria"]["reversal"]:
                misses.append((t, reader))
            assert not d["criteria"]["equivalent"]
        s = read(RESULTS / "award" / f"suggest-{reader}-o332.json")
        m = s["contrasts"]["main"]
        assert m["directional_and_harm_checks"] and min(m["primary"]["by_seed"]) > 0
        assert (
            round(m["primary"]["pp"], 2) == expected
            and min(m["primary"]["by_task"]) > 0
        )
        p = {
            k: v["pp"]
            for k, v in pairs[reader]["conflicts"].items()
            if isinstance(v, dict)
        }
        assert isclose(p["corrected"] - p["regressed"], p["fair_accuracy"])
        assert isclose((p["bad_accuracy"] + p["good_accuracy"]) / 2, p["fair_accuracy"])
        assert abs(p["fair_accuracy"]) < 0.5
        assert isclose(p["fair_accuracy"], -m["secondary_pp"]["random_accuracy"])
        assert isclose(p["bad_wrong"] - p["good_wrong"], -m["primary"]["pp"])
        x, y, z = repeat[reader]["advice"]["values"]
        assert isclose(x - y, z) and round(z, 2) == excess
    assert misses == [("apps", "o37")]

    def rows(name):
        return [
            row.strip().rstrip("\\").split("&")
            for row in (HERE / "tables" / (name + ".tex")).read_text().splitlines()
        ]

    headings = rows("heading")
    switches = (ROOT / "paper/branch/tables/hd_switch.tex").read_text().splitlines()
    counts = [[0, 0], [0, 0]]
    assert len(headings) == len(switches) == 6
    for main, raw in zip(headings, switches, strict=True):
        panel = raw.split("&")
        assert main[0] == panel[0] and int(main[4]) == int(panel[2])
        bucket = counts[int("APPS" in main[0])]
        bucket[0] += int(panel[2])
        bucket[1] += int(panel[5])
    assert counts == [[1998, 1764], [108, 90]]
    assert sum(n for _, n in counts) == 1854
    opening = (HERE / "opening.tex").read_text()
    assert "1,998 of 4,590 SQL comparisons and 108 of 1,152 on APPS" in opening
    assert "1,854 of these successes (1,764 SQL and 90 APPS)" in opening
    assert [sum(int(r[k]) for r in headings) for k in (4, 5)] == [2106, 0]
    assert 3 * sum(int(r[1]) for r in rows("main")) == 5742
    swaps = [r[-1].split("/") for r in rows("exchange")]
    assert tuple(sum(int(x) for x in col) for col in zip(*swaps)) == (6905, 7002)
    print(
        "Verified the paired counts, five-of-six reversal criterion, and advice contrasts"
    )


def check_build(mode):
    out = HERE / "build" / mode
    logs = (out / (mode + ".log")).read_text() + (out / "bib.log").read_text()
    assert not re.search(r"Warning|Overfull|Underfull|^! ", logs, re.M)
    assert digest(out / (mode + ".pdf")) == digest(HERE / (mode + ".pdf"))
    pages = (out / "text").read_text().split("\f")[:-1]
    assert "Abstract" in pages[0] and "Anonymous ACL submission" in pages[0]
    assert pages[0].index("Abstract") < pages[0].index("Figure 1:")
    assert "Conclusion" in pages[7] and "Limitations" in pages[7]
    assert "References" in pages[8] and "Supplementary" in pages[10]
    assert all("??" not in p for p in pages)
    text = " ".join(pages)
    for tag, n in [("Table", 29), ("Figure", 3)]:
        nums = sorted(int(v) for v in re.findall(tag + r" (\d+):", text))
        assert nums == list(range(1, n + 1)), (tag, nums)
    print(f"{mode}.pdf has {len(pages)} pages, conclusion on p. 8, clean logs")


if __name__ == "__main__":
    check_reports()
    for mode in ("correct", "review"):
        check_build(mode)
