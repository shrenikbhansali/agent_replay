"""Re-check one GSM8K screen before releasing any of that teacher's students."""

import argparse
import os
import numpy as np
from tiebench import hx, save_json, load_json, sha256_file
from . import ROOT, endorsement as e, endorsement_report as er

HOME = e.HOME.parent / "suggestion"
PLAN = "c247238bc4ac31ed737ddd3baaf5a64343af0b493c4b9b8db3c749ccc5695c6e"


def check():
    assert sha256_file(ROOT / "prereg/v4_suggestion.md") == PLAN


def path(model):
    assert model in e.MODELS
    return HOME / f"gate-{model}.json"


def pass_grid(uid, winning, scores):
    """Axes are front proposal, first letter, endorsed letter. Resolve ties by ID."""
    assert scores.shape == (2, 2, 3, 5)
    margin = scores[:, :, 1:, 0].astype(float) - scores[:, :, 1:, 1]
    ix = np.arange(2)
    a_original = (ix[:, None] ^ ix[None, :])[:, :, None]
    tied = int(hx(["suggestion", "gsm", str(uid)]), 16) % 2
    pick = np.where(margin == 0, tied, (margin < 0) ^ a_original)
    return pick == winning


def grid(model, ids):
    items, _ = e.cases("gsm")
    pool = {str(row[0]): row[4] for row in items}
    scores = np.load(e.paths(model, "gsm") / "scores.npy", allow_pickle=False)
    blocks = scores.reshape(len(ids), 2, 2, 3, 5)
    return np.stack(
        [pass_grid(u, pool[u], v) for u, v in zip(ids, blocks, strict=True)]
    )


def gate(model):
    check()
    ids, _, metrics, report = er.read(model, "gsm")
    table = report["aggregate"]
    release = table["pilot_support"]
    values = grid(model, ids)
    assert np.array_equal(values.mean((1, 2, 3)), metrics["retention"])
    index = HOME / f"accepted-{model}.npz"
    index.parent.mkdir(parents=True, exist_ok=True)
    if not index.exists():
        np.savez_compressed(index, ids=np.asarray(ids), accepted=values)
    with np.load(index, allow_pickle=False) as raw:
        assert ids == raw["ids"].tolist() and np.array_equal(values, raw["accepted"])
    record = dict(
        teacher=model,
        plan=PLAN,
        program=sha256_file(__file__),
        verifier=sha256_file(er.__file__),
        screen=hx(report),
        arrays=sha256_file(index),
        inputs=report["inputs"]["selected"],
        tokens=report["token_check"],
        job=os.environ["SLURM_JOB_ID"],
        source=report["receipt"]["job"],
        aggregate=table,
        release=release,
    )
    save_json(path(model), record)
    print(
        model,
        release,
        table["metrics"]["effect"],
        table["metrics"]["endorsement_among_accepted"],
    )


def accepted(model):
    check()
    record = load_json(path(model))
    assert record["plan"] == PLAN and record["program"] == sha256_file(__file__)
    assert record["release"] and record["aggregate"]["pilot_support"]
    index = HOME / f"accepted-{model}.npz"
    assert sha256_file(index) == record["arrays"]
    with np.load(index, allow_pickle=False) as raw:
        return dict(zip(raw["ids"].tolist(), raw["accepted"], strict=True))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("model", choices=e.MODELS)
    gate(cli.parse_args().model)
