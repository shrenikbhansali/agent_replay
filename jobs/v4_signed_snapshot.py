"""Print an ICE progress snapshot with no item data, prompts or scores."""

from collections import Counter
import datetime
import json
import v4_signed_queue as q


def snapshot():
    specs = q.graph()
    hist = q.ledger()
    slurm = q.queue()
    state = q.status(specs, hist, slurm)
    counts = Counter(state.values())
    fits = {
        x["out"].parent.name for tag, x in specs.items() if tag.startswith("sign-test-")
    }
    extra = {
        x["out"].parent.name
        for tag, x in specs.items()
        if tag.startswith("sign-matched-") and x["device"] != "cpu"
    }
    assert len(fits) == 380 and len(extra) == 60
    assert all(
        specs[parent]["out"] != node["out"]
        for node in specs.values()
        for parent in node["needs"]
    )
    table = [tag for tag in specs if tag.startswith("sign-cue-")]
    assert len(table) == 42
    for tag in table:
        name = tag.removeprefix("sign-cue-")
        assert name.endswith("-base-base-0") or name in fits
    actual = Counter(
        status for _, name, _, status in slurm if name.startswith("v4-sign-")
    )
    public = dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        program="jobs/v4_signed_queue.py",
        planned_nodes=len(specs),
        resources=dict(Counter(j["device"] for j in specs.values())),
        graph_state=dict(counts),
        slurm_including_controllers_and_diagnostics=dict(actual),
        current_controller=[
            jid for jid, name, _, _ in slurm if name.startswith("v4-sign-tick-")
        ],
        main_fits_planned=len(fits),
        same_acceptance_planned=len(extra),
        main_fit_receipts=sum(
            (q.WORK / "fits" / name / "complete.json").is_file() for name in fits
        ),
        main_transfer_receipts=sum(
            (q.WORK / "transfer" / name / "complete.json").is_file() for name in fits
        ),
        same_acceptance_receipts=sum(
            (q.WORK / "matched" / name / "complete.json").is_file() for name in extra
        ),
        table_evaluation_receipts=sum(specs[tag]["out"].is_file() for tag in table),
        submitted={
            tag: [x["job"] for x in history] for tag, history in hist.items() if history
        },
    )
    return public


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2, sort_keys=True))
