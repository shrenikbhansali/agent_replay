"""Two hybrid classroom displays. Neither training nor scoring alters the original chains."""

import sys
from argparse import ArgumentParser
from time import monotonic
from collections import Counter
from tiebench import load_json, sha256_file, hx
from . import ROOT, RUN, REPORT, single_chain as parent, single_chain_scores as prev

PLAN = "4b8f88ad65abbeb7312b8222e0c564623fce35d422920f5ce0fc1a63d616d90e"
OUT = REPORT / "relay_channels"
HOME = RUN / "relay_channels"
SIDES = ("FreshTies", "FreshSingles")
WEIGHTED = True


def make(m, s, a, z):
    assert z in SIDES and sha256_file(ROOT / "prereg/v4_relay_channels.md") == PLAN
    src, meta = parent.paths(m, s, a, "Last")
    note = load_json(meta)
    assert note["pin"] == parent.sign() and sha256_file(src) == note["raw"]
    assert note["seed"] == s + 1000 and note["history"] == a and note["middle"] == m
    (blocks,) = parent.d.cache.decode(src)
    assert hx(blocks) == note["content"] and len(blocks) == note["kept"]
    for side in parent.SIDES:
        assert parent.linked.schedule(blocks, s + 1000, side)[1] == note["plan"][side]
    q = parent.d.TEACH
    assert sha256_file(q) == load_json(parent.d.STAMP)["file"]
    ties = {r[0]: all(k is not None for k in r[4]) for r in parent.d.cache.decode(q)}
    assert len(ties) == 1804 and sum(ties.values()) == 1036
    mixed = []
    local = Counter()
    for i, views, reply in blocks:
        change = ties[i] == (z == "FreshTies")
        local["tie" if ties[i] else "single"] += 1
        assert len(views) == 2 and bool(views[0] != views[1]) == bool(
            parent.coin("teacher", s, i) != parent.coin("fresh", s, i)
        )
        x = views[int(change)]
        mixed.append([i, [x, x], reply])
    for k, num in local.items():
        assert note["stats"][k + "_used"] == num
    rows, contract = parent.linked.schedule(mixed, s + 1000, "Linked")
    for key, v in contract.items():
        for side in parent.SIDES:
            assert (note["plan"][side][key] == v) == (key != "views")
    return rows, contract


def station(m, s, a, z):
    _, cfg = parent.station(m, s, a, "Linked")
    cfg.update(
        side=z,
        protocol=PLAN,
        design=sha256_file(__file__),
        contract=make(m, s, a, z)[1],
    )
    return HOME / "fits" / f"{m}_{s}_{a}_{z}", cfg


def training(cfg, tok):
    rows, plan = make(cfg["middle"], cfg["pair"], cfg["history"], cfg["side"])
    assert plan == cfg["contract"] and cfg["protocol"] == PLAN
    return rows, plan


def outputs(m, s, a, z):
    folder, cfg = station(m, s, a, z)
    doc, raw = parent.io.collect(folder, cfg)
    views, marks = parent.targets(m, s, "Linked")
    assert (
        hx(views) == cfg["evaluation"]
        and doc["training"]["contract"] == cfg["contract"]
    )
    assert doc["training"]["initial"] != doc["training"]["final"]
    for side in parent.SIDES:
        _, ref, _ = prev.load(m, s, a, side)
        assert (
            ref["initial"] == doc["training"]["initial"] and ref["bank"] == cfg["bank"]
        )
    for (i, v), r in zip(views, raw, strict=True):
        assert r["id"] == i and len(v) == r["n_in"]
    return folder, cfg, doc, raw, marks


def run(m, s, a, z):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    folder, cfg = station(m, s, a, z)
    if (folder / "complete.json").exists():
        parent.io.collect(folder, cfg)
        return
    views, _ = parent.targets(m, s, "Linked")
    assert hx(views) == cfg["evaluation"]
    model, tok = parent.math_generate.load_model(cfg["reader"])
    model, proof = parent.mode_engine.fit(model, tok, cfg, sys.modules[__name__])
    assert proof["contract"] == cfg["contract"]
    parent.io.deliver(start, folder, cfg, model, tok, views, proof)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=parent.src.MODELS)
    cli.add_argument("s", type=int, choices=parent.SEEDS)
    cli.add_argument("a", choices=parent.HISTORIES)
    cli.add_argument("z", choices=SIDES)
    cli.add_argument("--check", action="store_true")
    r = cli.parse_args()
    case = (r.m, r.s, r.a, r.z)
    if r.check:
        print(station(*case)[0].name)
    else:
        run(*case)
