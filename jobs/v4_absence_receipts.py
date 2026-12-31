"""Publish only aggregate no-advice and retrospective reports after checking job state."""

import json
from collections import Counter
from datetime import datetime, timezone

import v4_award_queue as q
from v4_award_receipts import sha, save


def run():
    records = {}
    for line in (q.LOG / "submitted.jsonl").read_text().splitlines():
        r = json.loads(line)
        name = r["tag"]
        if name.startswith("absent-"):
            records.setdefault(name, []).append(r)
    states = q.status(records)
    summaries = {
        j["job"]: dict(
            task=name,
            minutes=j["minutes"],
            device=j["gpu"] or "cpu",
            status=states.get(j["job"], "unknown"),
        )
        for name, batch in records.items()
        for j in batch
    }
    parent = q.OUT / "teacher"
    folder = parent / "absence"
    setup = q.read(folder / "setup.json")
    for relpath, sig in setup["source"]["files"].items():
        assert sha(q.ROOT / relpath) == sig
    assert len(setup["weights"]) == 14
    jobs = {spec["task"] for spec in summaries.values()}
    assert {"absent-" + key for key in setup["weights"]} <= jobs
    receipt = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        jobs=summaries,
        states=dict(Counter(s["status"] for s in summaries.values())),
        setup=sha(folder / "setup.json"),
        n_per_benchmark=128,
        prompts=setup["prompts"],
        files=setup["source"]["files"],
    )
    save("absence-jobs.json", receipt)
    for name, path, source in [
        ("fallback", parent / "diagnostic.json", "replay_diagnostics.py"),
        ("absence", folder / "report.json", "absence_report.py"),
    ]:
        if not path.is_file():
            continue
        result = q.read(path)
        assert summaries[result["job"]]["status"] == "COMPLETED"
        assert result["source" if name == "fallback" else "script"] == sha(
            q.ROOT / "src/v4" / source
        )
        if name == "fallback":
            for d in ("math", "code"):
                assert result["models"][d]["report"] == sha(
                    parent / f"students/report-{d}.json"
                )
        else:
            assert result["setup"] == receipt["setup"]
        save(name + ".json", result)
    print(receipt["utc"], receipt["states"])


if __name__ == "__main__":
    run()
