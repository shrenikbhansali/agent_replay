"""Full-context scores on intact RewardBench 2 lists from frozen DPO checkpoints."""

import argparse
import os
import time
import numpy as np
from tiebench import sha256_file, hx, load_json, save_json, git_head_sha
from . import rb2_data as data, fine_score as f, tulu_score as hist, uf_network as net
from . import uf_dpo as dpo, uf_free as order, context_fit as fit

PUBLIC = ("base", "help", "prm", "mean", "overall")
PRECISIONS = ("bf16", "fp16", "fp32")
ORD = ("released", "reversed", "tie_aware")
MODES = ("full", "balance", "short", "order")
ARMS = ("min", "higher")
CHUNK = 100


def path(reader, mode, arm, seed, prec):
    return data.ROOTS / reader / prec / f"{mode}_{arm}_{seed}"


def source(reader, mode, arm, seed, deep=False):
    if reader == "tulu":
        assert arm in PUBLIC and mode == "public" and seed == 0
        d = f.t.heads.models()[arm]
        return None, dict(
            subject=d["revision"], matrix=f.t.heads.weights(f.t.STORAGE, arm, False)["sha256"]
        )
    assert reader in data.study.MODELS
    if arm == "base":
        assert seed == 0 and mode == "base"
        return None, dict(base=hx(data.study.b.configuration(reader)))
    if mode == "order":
        assert arm in ORD and seed in order.d.SEEDS
        p, z = order.source(reader, arm, seed, verify=deep)
        return p, dict(
            check=hx(z),
            config=sha256_file(p / "adapter_config.json"),
            weights=sha256_file(p / "adapter_model.safetensors"),
        )
    assert arm in ARMS and seed in data.study.SEEDS
    if mode == "short":
        dest = data.study.HOME / reader / fit.orig.name(arm, seed)
    else:
        assert mode in ("full", "balance")
        dest = fit.folder(reader, mode, arm, seed)
    cfg = load_json(dest / "fit.json")["config"]
    assert cfg["arm"] == arm and cfg["reader"] == reader and cfg["seed"] == seed
    assert cfg.get("mode", "short") == mode and cfg["protocol"] == data.study.PROTO
    if deep:
        if mode == "short":
            assert fit.original(reader, arm, seed)[0] == dest
        else:
            d, _, h = fit.bank.read(reader)
            assert fit.version(reader, d, h, mode, arm, seed) == cfg
    v, stamp = dpo.verify_fit(cfg, dest)
    return dest / "adapter", dict(fit=stamp, checks=hx(v["adapter"]), protocol=cfg["protocol"])


def config(reader, mode, arm, seed, precision, x, deep=False):
    assert precision in PRECISIONS
    assert precision == "fp32" or precision == ("fp16" if reader == "tulu" else "bf16")
    origin, meta = source(reader, mode, arm, seed, deep)
    lens = np.diff(x["offset"])
    cap = 12288 if reader == "tulu" else 8192
    blocks = list(net.batches(range(len(lens)), lens, cap, card=24))
    anchors = np.argsort(lens, kind="stable")[np.linspace(0, len(lens) - 1, 24, dtype=int)]
    cfg = dict(
        bank=sha256_file(data.LOCK),
        proof=meta,
        reader=reader,
        mode=mode,
        arm=arm,
        seed=seed,
        precision=precision,
        scoring=sha256_file(__file__),
        batching=sha256_file(net.__file__),
        public=sha256_file(hist.__file__),
        masked=sha256_file(f.__file__),
        schedule=hx(blocks),
        capacity=cap,
        anchors=data.study.b.sha_array(anchors),
    )
    return origin, blocks, anchors, cfg


def load(reader, mode, arm, seed, precision, x, allow=False):
    here = path(reader, mode, arm, seed, precision)
    digest = sha256_file(here / "complete.json")
    if not allow:
        assert load_json(here / "checked.json") == dict(complete=digest)
    done = load_json(here / "complete.json")
    _, blocks, anchors, cfg = config(reader, mode, arm, seed, precision, x)
    assert cfg == done["config"] and done["count"] == len(blocks)
    assert sha256_file(here / "scores.npy") == done["sha"]
    v = np.load(here / "scores.npy", allow_pickle=False)
    assert v.dtype == np.float64 and v.shape == (len(x["q"]), 2)
    assert np.isfinite(v).all() and v.max() <= 1e-6
    test = f.assess(v, done["ref"], x, anchors)
    assert test == done["anchors"] and test["valid"], test
    if reader == "tulu":
        assert done["extra"]["conversion"]["overflow"] == 0
        assert done["extra"]["matrix"] == cfg["proof"]["matrix"]
    return v, dict(
        receipt=digest, anchors=test, sha=done["sha"], seconds=done["seconds"], job=done["job"]
    )


def device(reader, arm, origin, precision):
    if reader == "tulu":
        model, matrix = hist.model(arm, None)
        return model, dict(conversion=f.convert(model, precision), matrix=matrix)
    import torch

    model = net.load(reader)
    if origin is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(origin), is_trainable=False)
    if precision == "fp32":
        model = model.to(dtype=torch.float32)
    return model.eval(), dict()


def compute(m, x, blocks, cfg, here):
    tic = time.monotonic()
    y = np.full((len(x["q"]), 2), np.nan)
    total = np.zeros(len(y), int)
    for j in range(0, len(blocks), CHUNK):
        chunk = blocks[j : j + CHUNK]
        idx = sum(chunk, [])
        stamp = hx([cfg, idx, j])
        fn = here / ("chunk_" + str(j) + ".npz")
        if fn.exists():
            with np.load(fn, allow_pickle=False) as z:
                assert z["proof"].item() == stamp
                y[idx] = z["scores"]
        else:
            for sub in chunk:
                b, q, n = f.examples(x, sub)
                y[sub] = f.masked(m, b, q, n).cpu().numpy()
            if not np.isfinite(y[idx]).all():
                raise FloatingPointError("non-finite scores")
            tmp = fn.with_suffix(".stage.npz")
            np.savez(tmp, proof=stamp, scores=y[idx])
            os.replace(tmp, fn)
        total[idx] += 1
        print(here.name, j, len(blocks), round(time.monotonic() - tic, 2), flush=True)
    assert np.all(total == 1)
    return y


def run(reader, mode, arm, seed, precision):
    import torch
    import transformers

    precision = precision or ("fp16" if reader == "tulu" else "bf16")
    start = time.monotonic()
    here = path(reader, mode, arm, seed, precision)
    here.mkdir(parents=True, exist_ok=True)
    x = data.load(reader)
    if not (here / "complete.json").exists():
        p, blocks, anchors, cfg = config(reader, mode, arm, seed, precision, x, deep=True)
        print(cfg, flush=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        m, extra = device(reader, arm, p, precision)
        assert data.LIMITS[reader] <= m.config.max_position_embeddings
        with torch.inference_mode():
            y = compute(m, x, blocks, cfg, here)
            ref = []
            for i in anchors:
                b, q, n = f.examples(x, [i])
                ref.append(hist.anchor(m, b[0], q[0], n[0]).astype(float).tolist())
            test = f.assess(y, ref, x, anchors)
            print("numerical verification", test, flush=True)
            np.save(here / "scores.npy", y, allow_pickle=False)
            rec = dict(
                config=cfg,
                sha=sha256_file(here / "scores.npy"),
                count=len(blocks),
                extra=extra,
                ref=ref,
                anchors=test,
                seconds=time.monotonic() - start,
                job=os.environ["SLURM_JOB_ID"],
                head=git_head_sha(),
                device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                transformers=transformers.__version__,
            )
            save_json(here / "complete.json", rec)
    _, rec = load(reader, mode, arm, seed, precision, x, allow=True)
    if not (here / "checked.json").exists():
        save_json(here / "checked.json", dict(complete=rec["receipt"]))
    print("verified", load(reader, mode, arm, seed, precision, x)[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=data.LIMITS)
    p.add_argument("mode", choices=(*MODES, "public", "base"))
    p.add_argument("arm", choices=(*ARMS, *PUBLIC, *ORD))
    p.add_argument("seed", type=int, nargs="?", default=0)
    p.add_argument("--precision", choices=PRECISIONS)
    run(**vars(p.parse_args()))
