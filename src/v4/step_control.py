"""Four separate optimizer trajectories sharing only the per-step treatment norm."""

from argparse import ArgumentParser
from random import Random
from time import monotonic
import math
import os
import numpy as np
from tiebench import hx, sha256_file, save_json, load_json, git_head_sha
from . import (
    ROOT,
    RUN,
    REPORT,
    hard_credit as h,
    gradient_share as gs,
    name_run,
    path_values as p,
    path_pack,
    path_run,
    step_opt as opt,
    math_generate,
)

LOCK = "e984820a15097bf6cee18fab3bc27322f557ac7eab08b19b1085b466a77d2ebb"
PLAN = ROOT / "prereg/v4_step_control.md"
ROOT_TAG = "step_control"
LOCAL = RUN / ROOT_TAG
OUT = REPORT / ROOT_TAG
ARMS = ("JF", "JL", "KF", "KL")
READERS = p.READERS
STAGES = ("raw", "full")
MODES = ("python", "sql", "math")


def seeds(mode):
    assert mode in MODES
    return p.SEEDS if mode == "math" else h.SEEDS


def setup(mode, reader, kind, seed):
    assert sha256_file(PLAN) == LOCK and reader in READERS and seed in seeds(mode)
    assert kind in STAGES
    if mode == "math":
        _, initial = path_run.station(reader, "sym", seed)
        ref = p.HIDDEN / "fits" / f"{reader}_forkF_{seed}" / "complete.json"
        anchor = load_json(ref)["train"]["initial"]
        parent = sha256_file(ref)
    else:
        rec, initial, att = h.calibration(mode, reader, seed)
        anchor = rec["initial"]
        parent = att["gradient"]
    folder = LOCAL / f"{mode}_{reader}_{kind}_{seed}"
    config = dict(
        mode=mode,
        reader=reader,
        seed=seed,
        kind=kind,
        protocol=LOCK,
        parent=parent,
        initial=anchor,
        archive=initial,
        source=sha256_file(__file__),
        engine=sha256_file(opt.__file__),
        inputs=sha256_file(path_run.__file__ if mode == "math" else h.__file__),
        construct=sha256_file(gs.__file__),
        identity=sha256_file(name_run.__file__),
    )
    return folder, config


def data(cfg, tok):
    seed, mode, reader = cfg["seed"], cfg["mode"], cfg["reader"]
    base = cfg["archive"]
    if mode == "math":
        rows, meta = path_pack.read(reader, "train")
        batch, proof = p.build(rows, seed, "sym")
        assert proof == meta["seeds"][str(seed)] and base["arm"] == "sym"
        ordered = list(rows)
        Random(seed).shuffle(ordered)
        choices = [None if j is None else (j, j + 1) for *_, j in ordered]
        n = 16
        assert sum(a is not None for a in choices) == 935
    else:
        rec, c, _ = h.calibration(mode, reader, seed)
        assert c == base
        batch, proof = h.td.training(base, tok)
        assert hx(proof) == rec["contract"]
        items = rec["measurement"]["items"]
        choices = [(z["j"], z["k"]) if h.amplitudes(z)[0] else None for z in items]
        n = 8
    assert len(batch) == 4 * len(choices) == n * proof["steps"]
    assert all(w == [1] * len(t) for q, t, w in batch)
    for i, option in enumerate(choices):
        if option is None:
            continue
        group = batch[4 * i : 4 * i + 4]
        a, b, j, k = gs.cols(group)
        assert option[0] == j and j < option[1] < min(len(a), len(b))
        if mode != "math":
            assert option[1] in k
    elig = sum(a is not None for a in choices)
    return (
        batch,
        choices,
        dict(n=n, steps=len(batch) // n, treated=elig, pairs=hx(choices), parent=proof),
    )


def signed_endpoints(model, tok, batch, choices):
    import torch

    out = []
    base = model.base_model.model
    with torch.inference_mode():
        for i, k in enumerate(choices):
            if k is None:
                continue
            cells = []
            group = batch[4 * i : 4 * i + 4]
            for pair in (group[:2], group[2:]):
                width = max(len(q) + len(t) for q, t, w in pair)
                ids = torch.tensor(
                    [
                        q + t + [tok.pad_token_id] * (width - len(q) - len(t))
                        for q, t, w in pair
                    ],
                    device=model.device,
                )
                z = base.model(input_ids=ids, use_cache=False).last_hidden_state
                for pos, (q, t, _) in enumerate(pair):
                    ix = [len(q) - 1 + j for j in k]
                    scores = base.lm_head(z[pos, ix]).float()
                    target = torch.tensor([t[j] for j in k], device=model.device)
                    values = torch.nn.functional.cross_entropy(
                        scores, target, reduction="none"
                    )
                    cells.append(values)
                del z
            out.append((cells[0] - cells[1] - cells[2] + cells[3]).cpu().tolist())
    assert np.asarray(out).shape == (sum(x is not None for x in choices), 2)
    return out


def stepsize(i, n):
    warm = max(1, int(0.05 * n))
    r = (
        (i + 1) / warm
        if i < warm
        else 0.55 + 0.45 * math.cos(math.pi * (i - warm) / (n - warm))
    )
    return 1e-4 * r


def base_model(reader, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    model, tok = math_generate.load_model(reader)
    model = gs.fresh(model, seed)
    model.train()
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules())
    params = [t for t in model.parameters() if t.requires_grad]
    return model, tok, params


def fit(mode, reader, kind, seed):
    import torch

    folder, cfg = setup(mode, reader, kind, seed)
    meta = folder / "fit.json"
    if meta.exists():
        receipt = load_json(meta)
        assert receipt["config"] == cfg
        for f, sig in receipt["files"].items():
            assert sha256_file(folder / f) == sig
        print("verified", folder.name)
        return
    start = monotonic()
    model, tok, params = base_model(reader, seed)
    assert name_run.weights(model) == cfg["initial"]
    batch, options, proof = data(cfg, tok)
    folder.mkdir(exist_ok=True, parents=True)
    x = torch.nn.utils.parameters_to_vector(params).detach()
    states = [opt.fresh(x) for _ in ARMS]
    print(folder.name, "active", proof["treated"], "parameters", x.numel(), flush=True)
    job = os.environ["SLURM_JOB_ID"]
    n = proof["n"]
    series = []
    for i in range(proof["steps"]):
        groups = batch[i * n : (i + 1) * n]
        active = options[i * (n // 4) : (i + 1) * (n // 4)]
        rate = stepsize(i, proof["steps"])
        terms = []
        losses = []
        for a, s in zip(ARMS, states, strict=True):
            opt.replace(params, s["weights"])
            b, h0, value, signed = opt.gradient(
                model,
                params,
                tok,
                groups,
                active,
                int(a[0] == "K"),
                1 if a[1] == "F" else -1,
            )
            rec = opt.current(s, b, h0, i + 1, rate)
            terms.append(rec)
            losses.append([value, signed])
        report = opt.advance(states, terms, kind)
        report.update(
            point=i + 1,
            losses=losses,
            active=sum(o is not None for o in active),
            lr=rate,
        )
        series.append(report)
        del terms, rec, b, h0
        if i % 10 == 0 or i + 1 == proof["steps"]:
            print(
                "step",
                i + 1,
                "of",
                proof["steps"],
                "elapsed",
                round(monotonic() - start, 2),
                "memory",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "positive",
                sum(r["target"] > 0 for r in series),
                "dropped",
                sum(r["dropped"] for r in series),
                flush=True,
            )
    assert sum(z["active"] for z in series) == proof["treated"]
    model.eval()
    model.gradient_checkpointing_disable()
    model.base_model.model.disable_input_require_grads()
    paths = {}
    files = {}
    for a, s in zip(ARMS, states, strict=True):
        opt.replace(params, s["weights"])
        name = f"{job}_{a}.pt"
        at = folder / name
        torch.save(s["weights"].cpu(), at)
        files[name] = sha256_file(at)
        sig = name_run.weights(model)
        assert sig != cfg["initial"]
        endpoints = signed_endpoints(model, tok, batch, options)
        paths[a] = dict(
            final=sig,
            step_sum=float(s["sum"].norm()),
            adam_sum=float(s["path"].norm()),
            motion=float((s["weights"] - x).norm()),
            endpoints=endpoints,
            path=name,
        )
        print(a, "endpoint", sig, "elapsed", round(monotonic() - start), flush=True)
    save_json(
        meta,
        dict(
            job=job,
            config=cfg,
            files=files,
            paths=paths,
            series=series,
            contract=proof,
            elapsed=monotonic() - start,
            device=torch.cuda.get_device_name(),
            head=git_head_sha(),
        ),
        privacy_check=False,
    )


def select(mode, reader, kind, seed):
    folder, cfg = setup(mode, reader, kind, seed)
    attach = folder / "fit.json"
    receipt = load_json(attach)
    assert receipt["config"] == cfg
    return folder, cfg, receipt, sha256_file(attach)


def restore(state, arm, folder, receipt):
    import torch

    data = receipt["paths"][arm]
    pth = folder / data["path"]
    assert sha256_file(pth) == receipt["files"][pth.name]
    x = torch.load(pth, weights_only=True, map_location="cpu")
    params = [t for t in state.parameters() if t.requires_grad]
    opt.replace(params, x.to(state.device))
    assert name_run.weights(state) == data["final"]
    state.eval()
    state.gradient_checkpointing_disable()
    state.base_model.model.disable_input_require_grads()


def arguments():
    a = ArgumentParser()
    a.add_argument("mode", choices=MODES)
    a.add_argument("reader", choices=READERS)
    a.add_argument("kind", choices=STAGES)
    a.add_argument("seed", type=int)
    return a


if __name__ == "__main__":
    fit(**vars(arguments().parse_args()))
