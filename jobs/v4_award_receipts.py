"""Write aggregate ICE receipts only. Never copy completions, reference programs or answer keys."""

from collections import Counter
from datetime import datetime, timezone
import json
import hashlib
import v4_award_queue as q

PUBLIC = q.ROOT / "results/v4/award"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def save(name, x):
    PUBLIC.mkdir(parents=True, exist_ok=True)
    (PUBLIC / name).write_text(json.dumps(x, indent=2, sort_keys=True) + "\n")


def main():
    graph = list(q.plan())
    active = q.queue()
    hist = q.history()
    states = q.status(hist)
    by_tag = q.classify(
        graph,
        hist,
        states,
        {name[3:] for _, name, _, _ in active if name.startswith("v4-award-")},
    )
    attempts = {
        r["job"]: dict(
            key=tag,
            gpu=r["gpu"],
            minutes=r["minutes"],
            status=states.get(r["job"], "UNKNOWN"),
            recovered=r.get("reconciled", False),
        )
        for tag, records in hist.items()
        for r in records
    }
    assert len(attempts) == sum(map(len, hist.values()))

    def category(tag):
        return tag.split("-")[1]

    tally = {
        group: dict(Counter(v for tag, v in by_tag.items() if category(tag) == group))
        for group in sorted({category(tag) for tag in by_tag})
    }
    machine = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        graph=len(graph),
        graph_sha=hashlib.sha256(
            json.dumps(graph, sort_keys=True).encode()
        ).hexdigest(),
        counts=dict(Counter(by_tag.values())),
        families=tally,
        by_state=dict(Counter(r["status"] for r in attempts.values())),
        jobs=attempts,
    )
    save("launch.json", machine)
    print(machine["utc"], machine["counts"], machine["by_state"])
    aggregates = {}
    for name in (
        "math",
        "code",
        "taco-support",
        "taco-check",
        "taco",
        "math-bank",
        "code-bank",
    ):
        f = q.W / f"{name}.json"
        if f.is_file():
            r = q.read(f)
            assert set(r).isdisjoint(
                {
                    "questions",
                    "answers",
                    "tasks",
                    "items",
                    "records",
                    "text",
                    "candidates",
                    "chosen",
                }
            )
            aggregates[name] = dict(file_sha256=sha(f), report=r)
    save("enrollment.json", aggregates)
    folder = q.OUT / "controls"
    fixture = q.read(folder / "fixture.json")
    matched = q.read(folder / "match.json")
    assert fixture["passed"] and fixture["source"] == matched["source"]
    assert all(
        digest == sha(folder / f"probe-{key}.json")
        for key, digest in matched["probes"].items()
    )
    cal = {k: v for k, v in matched.items() if k != "chosen"}
    cal["matched_triples"] = len(matched["chosen"])
    cal["manifest"] = sha(folder / "match.json")
    for k in q.STUDENTS:
        f = folder / f"diagnosis-{k}.json"
        if f.is_file():
            cal.setdefault("posthoc_checks", {})[k] = q.read(f)
    save("calibration.json", cal)


if __name__ == "__main__":
    main()
