"""Score new single-turn answers on MT-Bench. Never loads judge utilities."""

import argparse
from functools import lru_cache
import gc
import time

import numpy as np
from tiebench import hx, sha256_file, save_json, load_json, model_path
from . import upgrade_data as u, uf_dpo as run, uf_network as net, uf_free as src, uf_score as templates
from . import uf_checks

PLAN = "ed2961b834c13b0b8796ec11260c0ede3ec88de28ba708119ee0be599ae04e68"
SEED = u.d.SEEDS[0]
TAGS = ("base", *(str(k) + j for k in range(1, 8) for j in "pn"))


def verify():
    assert sha256_file(u.ROOT / "prereg/v4_upgrade_checks.md") == PLAN
    assert sha256_file(u.d.LOCK) == u.bank.FROZEN


def eligible(reader, tag):
    assert tag in TAGS
    if tag == "base":
        return None, dict(key="base")
    adapter, identity = src.source(reader, tag, SEED)
    return adapter, dict(handle=identity["fit_id"], metadata=hx(identity))


def pack(reader, tok):
    docs = u.read("docs")
    rows, clip = templates.tokenize(tok, docs, reader)
    parts, queries, cuts, offset = [], [], [], [0]
    u.bank.add_batch(parts, queries, cuts, offset, rows, clip)
    data = dict(
        tokens=np.concatenate(parts),
        q=np.asarray(queries, dtype=int),
        clip=np.asarray(cuts, bool),
        offset=np.asarray(offset, dtype=int),
    )
    sizes = np.diff(data["offset"])
    assert len(sizes) == len(docs) and np.all((data["q"] < sizes) & (data["q"] > 0))
    assert 24 <= len(docs) == 7 * load_json(u.LOCK)["panels"]["mt"]["count"]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return data, pad


@lru_cache(maxsize=1)
def inputs(reader):
    from transformers import AutoTokenizer

    verify()
    tok = AutoTokenizer.from_pretrained(model_path(reader), use_fast=True, local_files_only=True)
    x, pad = pack(reader, tok)
    sizes = np.diff(x["offset"])
    anchors = np.argsort(sizes, kind="stable")[np.linspace(0, len(sizes) - 1, 24, dtype=int)]
    cfg = dict(
        reader=reader,
        protocol=PLAN,
        order=u.bank.FROZEN,
        bank=sha256_file(u.LOCK),
        model=u.bank.configuration(reader),
        payload={k: u.bank.sha_array(v) for k, v in x.items()},
        pad=int(pad),
        anchors=anchors.tolist(),
        reader_api=sha256_file(run.__file__),
        scoring=sha256_file(net.__file__),
        template=sha256_file(templates.__file__),
        code=sha256_file(__file__),
    )
    return x, pad, anchors, cfg


def masked(model, doc, start):
    """One unpadded prompt and answer. Sum the response log probabilities alone."""
    import torch

    ids = torch.tensor(doc, dtype=torch.long, device=next(model.parameters()).device)[None, :]
    z = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    values = z[0, start - 1 : -1].float().log_softmax(dim=-1)
    lp = values.gather(1, ids[0, start:, None]).squeeze(1)
    assert len(lp) == len(doc) - start
    return float(lp.double().sum().item())


def validate(x, y, anchors, independent):
    assert y.shape == x["q"].shape and np.isfinite(y).all() and np.max(y) <= 1e-6
    assert len(independent) == len(anchors)
    denominator = (np.diff(x["offset"]) - x["q"])[anchors]
    gap = np.abs(y[anchors] - np.asarray(independent))
    error = gap / denominator
    assert np.isfinite(error).all()
    return dict(
        agree=bool(np.max(error) < 0.05),
        maximum=float(np.max(error)),
        n=len(error),
        mean=float(np.mean(error)),
        sum_peak=float(gap.max()),
    )


def location(reader, tag, prec):
    return u.LOCAL / reader / "mt" / prec / (tag + ".json")


def compute(reader, tag, prec):
    import torch

    path = location(reader, tag, prec)
    if path.exists():
        print("Existing", read(reader, tag, prec, False, True)[1])
        return
    tic = time.monotonic()
    x, pad, anchors, cfg = inputs(reader)
    adapter, info = eligible(reader, tag)
    model = net.load(reader)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    if prec == "fp32":
        model = model.to(dtype=torch.float32)
    model = model.eval()
    with torch.inference_mode():
        y = run.reader_logps(model, x, np.arange(len(x["q"])), pad)
        assert y.shape == (len(x["q"]),)
        off = x["offset"]
        actual = [masked(model, x["tokens"][off[k] : off[k + 1]], int(x["q"][k])) for k in anchors]
    checks = validate(x, y, anchors, actual)
    report = dict(
        config=hx(cfg),
        arm=info,
        subject=tag,
        precision=prec,
        reader=reader,
        device=run.information(),
        values=y.tolist(),
        independent=actual,
        checks=checks,
        seconds=time.monotonic() - tic,
    )
    save_json(path, report, privacy_check=False)
    print(reader, tag, checks, round(report["seconds"], 2), flush=True)
    assert checks["agree"]


def read(reader, tag, prec="bf16", check=False, local=False):
    x, pad, anchors, cfg = inputs(reader)
    _, info = eligible(reader, tag)
    path = location(reader, tag, prec)
    rec = load_json(path)
    assert rec["config"] == hx(cfg) and rec["arm"] == info
    assert rec["reader"] == reader and rec["subject"] == tag and rec["precision"] == prec
    y = np.array(rec["values"])
    checks = validate(x, y, anchors, rec["independent"])
    assert rec["checks"] == checks and checks["agree"]
    evidence = dict(
        input=sha256_file(path),
        rule=info,
        verified=checks,
        size=len(y),
        clipped=int(x["clip"].sum()),
        gpu=rec["device"]["gpu"],
        job=rec["device"]["job"],
        seconds=rec["seconds"],
    )
    if local:
        return y, evidence
    validation = u.PUBLIC / reader / "checks" / prec / (tag + ".json")
    digest = uf_checks.certify(validation, evidence, [evidence["job"]], check)
    return y, digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=u.d.MODELS)
    p.add_argument("tags", nargs="+", choices=TAGS)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for tag in a.tags:
        if a.check:
            print(read(a.reader, tag, a.precision, True)[1])
        else:
            import torch

            compute(a.reader, tag, a.precision)
            gc.collect()
            torch.cuda.empty_cache()
