"""Recover the letter choice, physical proposal and signed supervision separately."""

from argparse import ArgumentParser
import os
import numpy as np
from tiebench import hx, sha256_file, load_json, save_json
from . import chooser as c
from .order_inputs import digest


def decisions(m, ids, values):
    # Two labelings x two orders. 0 names the first original generator.
    assert values.shape == (len(ids) * 4, 5)
    coin = np.array([int(hx(["chooser", m, i]), 16) % 2 for i in ids])[:, None, None]
    margin = (values[:, 0] - values[:, 1]).reshape(-1, 2, 2)
    letter = (margin < 0).astype(int)
    flip = np.arange(2)[None, :, None]
    view = np.arange(2)[None, None, :]
    source = np.where(margin == 0, coin, letter ^ flip ^ view)
    slot = source ^ view
    z = 1 - slot.sum(2)
    assert np.isin(z, [-1, 0, 1]).all()
    assert np.array_equal(z != 0, source[:, :, 0] != source[:, :, 1])
    assert (np.where(z == 1, source[:, :, 0], 0) == 0).all()
    assert np.array_equal(
        source[margin == 0], np.broadcast_to(coin, source.shape)[margin == 0]
    )
    return source, slot, z, margin


def summarize(m, ids, values, letters):
    assert len(ids) == 1139 and len(set(ids)) == 1139
    assert len(letters) == len(set(letters)) == 2 and np.isfinite(values).all()
    assert (
        (values[:, :2] <= values[:, 3:4]) & (values[:, 2:3] >= values[:, 3:4])
    ).all()
    mass = np.exp(values[:, :2].astype(float) - values[:, 2:3]).sum(1).reshape(-1, 2, 2)
    assert mass.max() < 1.00001 and mass.min() >= 0
    choice, slot, z, margin = decisions(m, ids, values)
    unconstrained = np.isin(values[:, 4], letters).reshape(-1, 2, 2)
    assert np.array_equal(values[:, 4], np.rint(values[:, 4]))
    arr = values.reshape(-1, 2, 2, 5)
    stats = {}
    for j, label in enumerate(["AB", "BA"]):
        v = z[:, j]
        ties = margin[:, j] == 0
        keep = (np.abs(margin[:, j]) > 0.25).all(1)
        for front in (0, 1):
            selected = np.asarray(letters)[slot[:, j, front] ^ j]
            mask = unconstrained[:, j, front] & ~ties[:, front]
            assert np.array_equal(selected[mask], arr[mask, j, front, -1])
        follow = int((v == 1).sum())
        oppose = int((v == -1).sum())
        assert follow - oppose == int(v.sum()) == int((1 - 2 * slot[:, j]).sum() / 2)
        stats[label] = dict(
            n=len(v),
            first=follow,
            last=oppose,
            invariant=int((v == 0).sum()),
            b=float(v.mean()),
            first_pct=float(100 * (slot[:, j] == 0).mean()),
            unforced_pct=float(unconstrained[:, j].mean() * 100),
            mass=float(mass[:, j].mean()),
            mass_under_01=int((mass[:, j] < 0.01).sum()),
            quantiles=np.percentile(mass[:, j], [0, 10, 50, 90, 100]).tolist(),
            ties=int(ties.sum()),
            margin=np.percentile(abs(margin[:, j]), [0, 10, 50, 90, 100]).tolist(),
            separated=int(keep.sum()),
            b_separated=float(v[keep].mean()) if keep.any() else None,
        )
    consistent = dict(
        same_choice=float((choice[:, 0] == choice[:, 1]).mean()),
        b_balanced=float(z.mean()),
    )
    return choice, stats, consistent


def recover(m, required=True):
    _, _, flat, plan = c.read(m)
    roster = c.items()
    ids = [r[0] for r in roster]
    assert hx(ids) == plan["roster"]
    dest, stamp, doc = c.files(m)
    ref = load_json(stamp)
    assert ref["output"] == sha256_file(dest) and ref["config"] == plan
    with np.load(dest, allow_pickle=False) as z:
        assert set(z) == {"single", "scores"}
        main, single = z["scores"], z["single"]
        raw = digest(z)
    assert main.dtype == single.dtype == np.float32 and single.shape == (32, 5)
    check = main.copy()
    check[flat] = single
    pick, stats, con = summarize(m, ids, main, plan["letters"])
    alt, _, _ = summarize(m, ids, check, plan["letters"])
    change = abs((main[flat, 0] - main[flat, 1]) - (single[:, 0] - single[:, 1]))
    mapping = pick[:, 0, :].tolist()
    record = dict(
        model=m,
        choice_digest=hx(mapping),
        score_arrays=raw,
        rows=hx(ids),
        stats=stats,
        labels=con,
        single_compare=dict(
            n=len(flat),
            changed=int((alt != pick).sum()),
            max_logit_change=float(change.max()),
            avg_logit_change=float(change.mean()),
        ),
        input=plan["inputs"],
        output=sha256_file(stamp),
        job=ref["job"],
        script=sha256_file(__file__),
        plan=c.LOCK,
    )
    if required:
        saved = load_json(doc)
        assert saved.pop("verifier") != ref["job"] and saved == record
    return dict(zip(ids, mapping, strict=True)), record


def check(m, verify=False):
    who = os.environ["SLURM_JOB_ID"]
    _, _, doc = c.files(m)
    _, cert = recover(m, False)
    assert cert["job"] != who
    if not verify and not doc.exists():
        save_json(doc, dict(**cert, verifier=who))
    recover(m)
    print(m, cert["stats"], cert["single_compare"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=c.ALL)
    p.add_argument("--verify", action="store_true")
    check(**vars(p.parse_args()))
