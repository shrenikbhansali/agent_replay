"""Regrade teaching logs and prepare blinded source indicators, without any reply text."""

from argparse import ArgumentParser
import numpy as np
from tiebench import sha256_file, load_json, save_json, hx
from . import inherit_bank as bank, inherit_inputs as d
from .order_inputs import digest

FIELDS = (
    "yes",
    "bad",
    "draft",
    "draft_error",
    "path",
    "wrong_path",
    "block",
    "box",
    "verbose",
    "verbose_right",
    "capped",
)
COLUMNS = FIELDS + ("selected", "reference", "identical", "both_traces")
MARKERS = ("valid_first",)


def audited(m, seed, check):
    raw_path, proof = bank.paths(m, seed)
    data = load_json(proof)
    assert data["pin"] == bank.components(m, seed)
    teach, _, meta = d.read(m)
    logs, evidence = bank.teaching_history(m, seed, meta, teach)
    assert evidence == data["teachers"]
    records, census = d.teaching_set()
    assert meta["train"] == census and len(records) == data["counts"]["presented"]
    pack = list(d.d.cache.decode(raw_path))
    assert sha256_file(raw_path) == data["archive"] and hx(pack) == data["source"]
    kept = {e[0] for e in pack}
    assert len(kept) == len(pack) == data["counts"]["retained"]
    if data["advance"]:
        assert data["schedules"] == bank.verify_arms(pack, seed)
    refs = 0
    chosen = [bank.checkup.NAMES.index(k) for k in FIELDS]
    labels = []
    isfirst = []
    for i, _, gt, _, _, a, b in records:
        assert (a.final == gt) != (b.final == gt)
        isfirst.append(a.final == gt)
        v, w = [tuple(d.d.p.trace(z)) for z in ((a, b) if a.final == gt else (b, a))]
        assert v[-1] == gt and w[-1] != gt
        both = []
        for arm in d.PRE:
            pair = [logs[arm][i + ":" + mode] for mode in d.prose.MODES[1:]]
            ids = []
            traces = []
            for y in pair:
                q = bank.checkup.grade(y, gt, w[-1], v, w)
                flags = [int(q[j]) for j in chosen]
                ref = bool(bank.PATTERN.search(y["raw"]))
                refs += int(i in kept and ref)
                ids.append(
                    flags
                    + [int(i in kept), int(ref), int(pair[0]["raw"] == pair[1]["raw"])]
                )
                traces.append(bank.checkup.numbers(y["raw"]))
            for q in ids:
                q.append(int(bool(traces[0]) and bool(traces[1])))
            both.append(ids)
        labels.append(both)
    assert refs == data["counts"]["references"]
    x = np.array(labels, np.uint8).transpose(1, 0, 2, 3)
    assert (x <= 1).all()
    terms = {
        k: bank.va.align(x[None, ..., COLUMNS.index(k), None], isfirst)
        for k in bank.joint.NAMES
    }
    stats = bank.va.concordance(terms)
    z = x[0, :, 0, COLUMNS.index("selected")].astype(bool)
    ok = stats["accepted"][0].astype(bool)
    assert int(ok.sum()) == data["counts"]["accepted"] and ok[z].all()
    for k, mask in (
        ("all", np.ones(len(records), bool)),
        ("accepted", ok),
        ("selected", z),
    ):
        if not mask.any():
            assert k not in data["measures"]
            continue
        entry = data["measures"][k]
        assert int(mask.sum()) == entry["n"]
        assert (
            abs(x[:, mask, :, FIELDS.index("block")].mean() * 100 - entry["format"])
            < 1.0e-8
        )
        for field, y in stats.items():
            assert abs(y[0, mask].mean() * 100 - entry[field]) < 1.0e-8
    arrays = dict(outcomes=x, masks=np.array(isfirst, np.uint8)[:, None])
    report = dict(
        reader=m,
        seed=seed,
        protocol=d.LOCK,
        source=sha256_file(proof),
        program=sha256_file(__file__),
        data=digest(arrays),
        fields=list(COLUMNS),
        flags=list(MARKERS),
        n=len(records),
        order=hx([e[0] for e in records]),
        totals=x.sum(1).tolist(),
    )
    folder = d.LOCAL / "grades"
    folder.mkdir(exist_ok=True)
    f = folder / f"{m}_{seed}.npz"
    if not check and not f.exists():
        np.savez_compressed(f, **arrays)
    with np.load(f, allow_pickle=False) as z:
        assert digest(dict(z)) == report["data"]
    report["measurement"] = sha256_file(f)
    out = d.OUT / "grades" / (f.stem + ".json")
    if not check and not out.exists():
        save_json(out, report)
    assert load_json(out) == report
    print(m, seed, len(records), len(pack), refs, report["data"])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=d.READERS)
    cli.add_argument("seed", type=int, choices=d.SEEDS)
    cli.add_argument("--check", action="store_true")
    audited(**vars(cli.parse_args()))
