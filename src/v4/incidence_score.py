"""Score the same historical and randomly exposed preference panels under fixed fits."""

import argparse
from tiebench import git_head_sha, load_json, sha256_file, hx
from . import incidence_data as b, fallback_fit as engine, channel_fit as ch

dpo = engine.base
nn = engine.nn
MODELS = ("ref", *b.SOURCES)


def folder(reader, arm, j):
    return b.HOME / reader / f"{arm}_{j}"


def origin(reader, arm, j):
    assert reader in b.READERS and arm in MODELS
    if arm == "ref":
        assert j == 0
        return None, None
    assert 1 <= j <= 3
    if arm == "natural":
        seed = b.d.SEEDS[j - 1]
        root = dpo.resolve(reader, "natural", 0, 1, seed)
        config = load_json(root / "fit.json")["config"]
        assert (
            config["rule"] == 0
            and config["orientation"] == 1
            and config["design"] == b.b.FROZEN
        )
        parent = b.b.HOME / reader
    else:
        seed = b.c.SEEDS[j - 1]
        treatment = "pp" if arm == "h4" else "p"
        parent = ch.b.HOME / reader
        root = parent / ch.key(arm, treatment, seed)
        config = load_json(root / "fit.json")["config"]
        assert config["arm"] == treatment and config["design"] == ch.b.DATA
    assert (
        config["reader"] == reader
        and config["domain"] == arm
        and config["seed"] == seed
    )
    assert config["inputs"] == sha256_file(parent / "data/complete.json")
    assert config["reference"] == sha256_file(parent / "ref/complete.json")
    record, stamp = dpo.verify_fit(config, root)
    assert record["config"] == config and config["model"] == sha256_file(nn.__file__)
    return root / "adapter", dict(seed=seed, files=hx(record["adapter"]), fit=stamp)


def config(reader, arm, j):
    path, meta = origin(reader, arm, j)
    return path, dict(
        reader=reader,
        arm=arm,
        index=j,
        origin=meta,
        bank=sha256_file(b.LOCK),
        scorer=sha256_file(engine.__file__),
        base=sha256_file(nn.__file__),
        source=sha256_file(__file__),
    )


def scores(reader, arm, j, n):
    _, cfg = config(reader, arm, j)
    return engine.read_scores(folder(reader, arm, j), cfg, n)


def run(reader, arm, j):
    import torch
    from peft import PeftModel

    torch.backends.cuda.enable_cudnn_sdp(False)
    a, _, _ = b.load(reader)
    path = folder(reader, arm, j)
    src, cfg = config(reader, arm, j)
    if (path / "complete.json").is_file():
        scores(reader, arm, j, len(a["q"]))
        return
    net = nn.load(reader)
    if src is not None:
        net = PeftModel.from_pretrained(net, str(src), is_trainable=False)
    # The scorer never sees treatment labels or the answer's role in any data file.
    inputs = {k: a[k] for k in ("offset", "tokens", "q")}
    values, report = engine.measure(net.eval(), inputs, int(a["pad"][0]))
    meta = dict(
        config=cfg,
        device=dpo.information(),
        eval=report,
        commit=git_head_sha(),
        peak=float(torch.cuda.max_memory_allocated() / 1e9),
    )
    print(report, engine.write_scores(path, values, meta), flush=True)
    scores(reader, arm, j, len(a["q"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=b.READERS)
    p.add_argument("arm", choices=MODELS)
    p.add_argument("j", type=int, choices=(0, 1, 2, 3))
    run(**vars(p.parse_args()))
