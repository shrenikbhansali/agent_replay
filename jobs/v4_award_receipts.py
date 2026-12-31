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


def composition_pilot(by_tag):
    # Only the discovery seed. The remaining paired seeds keep a separate report.
    totals = {}
    for k in q.STUDENTS:
        rows = {}
        for a, seed in (("base", 0), ("live-0", 259201), ("live-1", 259201)):
            name = f"{k}-{a}-{seed}"
            if by_tag.get("award-func-" + name + "-grade") != "complete":
                continue
            folder = q.OUT / "controls" / "functional" / name
            rec = q.read(folder / "grade.json")
            check = q.read(folder / "done.json")
            assert (
                rec["answers"] == check["digest"] and rec["config"] == check["config"]
            )
            metrics = rec["metrics"]
            assert (
                len(metrics) == 1536
                and rec["digest"]
                == hashlib.sha256(
                    json.dumps(
                        metrics,
                        sort_keys=True,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest()
            )
            assert rec["source"]["analysis"] == sha(
                q.ROOT / "src/v4/functional_report.py"
            )
            result = dict(
                grade_job=rec["job"],
                generation_job=rec["generated"],
                receipt=sha(folder / "grade.json"),
                prompt_hash=rec["config"]["prompts"],
            )
            for guide, offset in [("permissive", 0), ("syntax", 8)]:
                mixed = [
                    [metrics[i + j] for j in (1, 2, 5, 6)]
                    for i in range(offset, len(metrics), 16)
                ]
                whole = [
                    metrics[i + j]
                    for i in range(offset, len(metrics), 16)
                    for j in (0, 3, 4, 7)
                ]
                both = [entry for group in mixed for entry in group]
                assert len(whole) == len(both) == 384 and len(mixed) == 96
                result[guide] = dict(
                    mixed_correct=sum(x[0] for x in both),
                    whole_correct=sum(x[0] for x in whole),
                    all_four=sum(all(x[0] for x in group) for group in mixed),
                    mixed_invalid=sum(x[1] for x in both),
                    mixed_cap=sum(x[2] for x in both),
                    mixed_copy=sum(x[3] for x in both),
                    output12_on21=sum(x[5] == 1 for x in both[1::2]),
                    output21_on12=sum(x[5] == 2 for x in both[::2]),
                )
            rows[a] = result
        if len(rows) == 3:
            assert len({x["prompt_hash"] for x in rows.values()}) == 1
            totals[k] = rows
    if totals:
        save("composition-pilot.json", dict(n=96, seed=259201, models=totals))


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
    adjusted = q.LOG / "award-timelimit.jsonl"
    if adjusted.is_file():
        for line in adjusted.read_text().splitlines():
            change = json.loads(line)
            job = attempts[change["job"]]
            assert job["minutes"] == change["old"] and job["key"].startswith(
                "award-tab-"
            )
            job.update(initial_minutes=job["minutes"], minutes=change["minutes"])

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
    composition_pilot(by_tag)
    # These files contain aggregate rates, training counts and hashes only.
    # Never export accepted-*.npz, data packs, per-example scores or student replies.
    for model in ("ms24", "o332"):
        for check in ("gate", "sign"):
            name = f"{check}-{model}"
            if by_tag.get("award-suggest-" + name) == "complete":
                rec = q.read(q.OUT / f"suggestion/{name}.json")
                if check == "gate" and by_tag.get("award-endorse-report") == "complete":
                    assert (
                        q.read(q.OUT / "endorsement/report.json")["pilot"][model]
                        == rec["release"]
                    )
                save(f"suggest-{name}.json", rec)
        draws = [f"{reader}-{model}" for reader in ("qwen3", "o37")]
        if all(
            by_tag.get("award-suggest-draw-" + label) == "complete" for label in draws
        ):

            def retained(label):
                record = q.read(q.OUT / f"suggestion/{label}.json")
                return {
                    seed: {
                        arm: {k: spec[k] for k in ("counts", "groups")}
                        for arm, spec in block.items()
                    }
                    for seed, block in record["schedule"].items()
                }

            left, right = map(retained, draws)
            assert left == right
            save(f"suggest-draws-{model}.json", left)
    for reader in ("qwen3", "o37"):
        for source in ("tie", "ms24", "o332"):
            name = f"{reader}-{source}"
            if by_tag.get("award-suggest-report-" + name) == "complete":
                save(
                    f"suggest-{name}.json",
                    q.read(q.OUT / f"suggestion/report-{name}.json"),
                )
    for model in ("ms24", "q314", "o332", "phi14"):
        if by_tag.get(f"award-language-{model}-report") == "complete":
            save(
                f"language-{model}.json",
                q.read(q.OUT / f"advice_language/{model}/report.json"),
            )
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
    for tag, file, target in (
        ("interim", "first-pairs.json", "first-pairs.json"),
        ("linkgrid-input", "curve/input.json", "curve-input.json"),
        ("endorse-report", "endorsement/report.json", "endorsement.json"),
        (
            "combine-report-pilot",
            "controls/combinations/pilot.json",
            "splice-pilot.json",
        ),
        (
            "combine-report-follow",
            "controls/combinations/follow.json",
            "splice-follow.json",
        ),
        ("tab-report", "controls/report.json", "controls.json"),
        ("num-report", "controls/readout/report.json", "readout.json"),
        ("func-report", "controls/functional/report.json", "composition.json"),
    ):
        if by_tag.get("award-" + tag) == "complete":
            save(target, q.read(q.OUT / file))
    tables = {}
    for d in ("math", "code"):
        for tag, file in (
            ("panel-" + d, "panel-" + d),
            ("cheap-" + d, "cheap-" + d),
            ("components-" + d, "students/components-" + d),
            ("replay-support-" + d, "support-" + d),
            ("transfer-admit-" + d, "students/" + d),
            ("transfer-report-" + d, "students/report-" + d),
            ("labels-report-" + d, "numbering/report-" + d),
        ):
            if by_tag.get("award-" + tag) == "complete":
                tables[tag] = q.read(q.OUT / "teacher" / (file + ".json"))
    if by_tag.get("award-public-taco") == "complete":
        tables["public-taco"] = q.read(q.OUT / "teacher/public/summary.json")
    for split in ("train", "screen"):
        if by_tag.get("award-mix-grade-" + split + "-0") == "complete":
            file = q.OUT / "mixed" / f"{split}-0.json"
            obj = q.read(file)
            assert sha(file.with_name(f"{split}-0-items.json")) == obj["rows"]
            tables[split + "-granite-study"] = dict(
                report_sha256=sha(file), release=obj["release"], stats=obj["stats"]
            )
    if tables:
        save("replacement.json", tables)
    if by_tag.get("award-transfer-check") == "complete":
        checks = q.read(q.OUT / "teacher/students/fixture.json")
        assert checks["passed"]
        sensitivity = {"initial": checks["early_splice"], "job": checks["job"]}
        for k in q.STUDENTS:
            for part in ("core", "controls"):
                if by_tag.get(f"award-semantic-{k}-{part}") == "complete":
                    sensitivity[k + "-" + part] = q.read(
                        q.OUT / f"controls/combinations/sensitivity-{k}-{part}.json"
                    )
        save("splice-diagnostic.json", sensitivity)


if __name__ == "__main__":
    main()
