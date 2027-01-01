"""Offline integrity checks of the frozen packets, answers and grade summaries."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from packets import GROUPS, HERE, VERSION, create, digest, pdf
from transitions import PUBLIC

sys.path.insert(0, str(HERE.parent))
from packet import render  # noqa: E402
from review_cli import arguments  # noqa: E402


def packets(folder):
    log = json.loads((HERE / "manifest.json").read_text())
    assert log["commit"] == VERSION
    original = (HERE / "anonymous.pdf").read_bytes()
    assert original == pdf("paper/correct/review.pdf")
    assert digest(original) == log["anonymous_sha256"]
    render(HERE / "anonymous.pdf", folder / "input")
    for stage in ("blind", *GROUPS, "historical"):
        if stage != "blind":
            create(folder, stage)
            assert (
                json.loads((folder / stage / "sources.json").read_text())
                == log["sources"][stage]
            )
        for who in ("codex", "claude"):
            name = f"{stage}-{who}"
            entry = log["reviews"][name]
            if stage == "blind":
                work = folder / "input"
                prompt = (HERE.parent / "REVIEWER.md").read_text().strip()
                body = (work / "submission.txt").read_text()
            else:
                work = folder / stage / who
                prompt = (work / "role.md").read_text().strip()
                body = (work / "request.txt").read_text()
            images = sorted(work.glob("p-*.jpg"))
            (work / "request.txt").write_text(body)
            # Only encode the request. No CLI is run.
            _, request = arguments(
                who, "unused", entry["model"], work, (prompt, body, images)
            )
            assert len(images) == entry["images"]
            assert (
                digest(b"".join(x.read_bytes() for x in images))
                == entry["images_sha256"]
            )
            assert digest(prompt.encode()) == entry["system_sha256"]
            assert digest(body.encode()) == entry["text_sha256"]
            assert digest(request.encode()) == entry["stdin_sha256"]
            assert (
                digest((HERE / (name + ".md")).read_bytes()) == entry["response_sha256"]
            )
    times = log["reviews"]
    assert max(times[f"blind-{p}"]["finished"] for p in ("codex", "claude")) < min(
        v["started"] for k, v in times.items() if not k.startswith("blind")
    )
    print("Verified all ten requests and responses.")


def transitions():
    saved = json.loads((HERE / "transitions.json").read_text())
    panels = saved["transitions"]
    assert len(panels) == 7
    for rule in ("after", "proposal"):
        pooled = [[0] * 4 for _ in range(4)]
        exact = 0
        for panel, statistics in panels.items():
            if panel == "pooled":
                continue
            evidence = json.loads(
                (PUBLIC / "quality" / f"{panel}_opp_3s.json").read_text()
            )["counts"]["all"][rule]
            exact += evidence.get("exact_on_conflict", 0)
            m = statistics[rule]["matrix"]
            for i, row in enumerate(m):
                for j, n in enumerate(row):
                    pooled[i][j] += n
            assert m[1][2] + m[2][1] == evidence["exact_change"]
            assert sum(m[1] + m[2]) == evidence["unequal"]
            assert (
                sum(m[i][j] for i in range(4) for j in range(4) if i != j)
                == evidence["either_grade_changed"]
            )
            assert sum(m[0] + m[1] + m[2] + m[3]) == evidence["n"]
            for statistic, test in (
                ("grade_loss", int.__gt__),
                ("grade_gain", int.__lt__),
            ):
                wins = [0, 1, 1, 2]
                assert (
                    sum(
                        m[i][j]
                        for i in range(4)
                        for j in range(4)
                        if test(wins[i], wins[j])
                    )
                    == evidence[statistic]
                )
        assert pooled == panels["pooled"][rule]["matrix"]
        assert exact == {"after": 1, "proposal": 6584}[rule]
    print("Checked the aggregate transition tables against the six published reports.")


if __name__ == "__main__":
    transitions()
    with TemporaryDirectory() as work:
        packets(Path(work))
