"""Score unchanged four-way readers against independent proposal collections."""

import argparse
from tiebench import load_json, sha256_file, save_json
from . import ROOT
from .competition import FIXED, TEST, ARMS, evaluate, path

SOURCE = {"public_bird": "bird", "spider": "bird", "apps": "lcb"}
PRE = "3670b5b308d159c594ace60bdae59feb534b580363dbb637b3fb5b8722cf52fd"


def load_target(target):
    names = FIXED + TEST[SOURCE[target]]
    if target == "apps":
        from .apps_generate import panel

        return panel(names)
    from .published import panel

    return panel(target.removeprefix("public_"), names)


def enrollment(target, reader, arm, seed):
    assert sha256_file(ROOT / "prereg/v4_four_transfer.md") == PRE
    task = SOURCE[target]
    tr = path("screen", task, reader, arm, seed)
    stage = load_json(tr / "training.json")
    done = load_json(tr / "complete.json")
    assert (
        stage["args"]
        == done["args"]
        == dict(tag="screen", task=task, reader=reader, arm=arm, seed=seed)
    )
    assert done["fit"] == sha256_file(tr / "training.json")
    if stage["stats"]:
        assert stage["stats"]["adapter"] == sha256_file(tr / "adapter/adapter_model.safetensors")
    else:
        assert arm in ("base", "verify_base") and seed == 140601
    record = dict(
        stage,
        args={**stage["args"], "tag": "xfer-" + target},
        source=sha256_file(tr / "complete.json"),
        enrollment=PRE,
    )
    return tr, record


def main(target, reader, arm, seed):
    from .choice import load_reader
    from .crosswork import messages
    from .banks import load_panel

    tr, record = enrollment(target, reader, arm, seed)
    args = argparse.Namespace(**record["args"])
    root = path(args.tag, args.task, reader, arm, seed)
    assert not (root / "complete.json").exists()
    p = load_target(target)
    src = load_panel(args.task, models=FIXED + TEST[args.task])
    if target != "apps":
        assert not set(p.cluster) & set(src.cluster)
    stems = messages(target, p)
    receipt = root / "training.json"
    if receipt.exists():
        assert load_json(receipt) == record
    else:
        save_json(receipt, record)
    print(args, len(p.rows), record["source"])
    model, tok = load_reader(reader, tr / "adapter" if record["stats"] else None)
    evaluate(model, tok, args, root, sha256_file(receipt), panel=p, stems=stems)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=SOURCE)
    ap.add_argument("reader")
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=140601)
    main(**vars(ap.parse_args()))
