"""Measure both signed training gradients at common parameters with the frozen amplitudes."""

from argparse import ArgumentParser
from time import monotonic
import os
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file, assert_privacy_clean
from . import (
    REPORT,
    RUN,
    hard_credit as design,
    gradient_share as gs,
    name_run as worker,
)


def setup(mode, reader, seed, point):
    assert point == "initial" or (point == "final" and seed == design.SEEDS[0])
    origin, config, meta = design.calibration(mode, reader, seed)
    _, cfg, ref, archive = gs.setup(mode, reader, seed)
    assert cfg == config and origin["source"] == archive
    items = origin["measurement"]["items"]
    fixed = [
        (i, *design.amplitudes(z))
        for i, z in enumerate(items)
        if design.amplitudes(z)[0]
    ]
    assert fixed
    fingerprint = hx([(i, items[i]["j"], items[i]["k"], a, b) for i, a, b in fixed])
    contract = dict(
        config=cfg,
        point=point,
        reference=archive,
        selection=fingerprint,
        script=sha256_file(__file__),
        implementation=sha256_file(design.__file__),
        **meta,
    )
    name = f"{mode}_{reader}_{seed}_{point}.json"
    return (RUN / "hard_signal" / name, contract, ref, items, fixed)


def grams(models, tok, rows, items, active):
    import torch

    models.train()
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in models.modules())
    models.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    models.enable_input_require_grads()
    params = [p for p in models.parameters() if p.requires_grad]
    n = sum(p.numel() for p in params)
    assert n > 0 and all(p.dtype == torch.float32 for p in params)
    total = torch.zeros((2, n), device=models.device, dtype=torch.float32)
    cur = torch.empty_like(total)
    step = torch.empty_like(total)
    slots = [x["k"] for x in items]
    records = []
    steps = []
    for j, (i, a, b) in enumerate(active):
        old = items[i]
        group = rows[i * 4 : i * 4 + 4]
        effects, now = gs.objectives(
            models.base_model.model, tok, group, old["den"], i, slots
        )
        for key in ("k", "m", "j", "unit", "den"):
            assert old[key] == now[key]
        for index, source in ((0, 0), (1, 3)):
            part = torch.autograd.grad(effects[source], params, retain_graph=index == 0)
            torch.cat([z.flatten() for z in part], out=cur[index])
            del part
        del effects
        raw = (cur @ cur.T).cpu().double().tolist()
        cur[0].mul_(a)
        cur[1].mul_(b)
        if j == 0 or active[j - 1][0] // 2 != i // 2:
            step.copy_(cur)
        else:
            step.add_(cur)
        if j + 1 == len(active) or active[j + 1][0] // 2 != i // 2:
            steps.append((step @ step.T).cpu().double().tolist())
        total.add_(cur)
        records.append(
            dict(
                unit=i,
                batch=i // 2,
                gram=raw,
                likelihoods=[now["regions"][k][1:] for k in ("first", "hard")],
            )
        )
        if j % 48 == 0:
            print("measured", j + 1, "of", len(active), "paired positions", flush=True)
    return dict(
        steps=steps,
        records=records,
        net=(total @ total.T).cpu().double().tolist(),
        dimensions=n,
    )


def collect(mode, reader, seed, point):
    from .math_generate import load_model
    import torch

    t = monotonic()
    path, c, ref, items, active = setup(mode, reader, seed, point)
    if path.is_file():
        assert load_json(path)["spec"] == c
        return
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = load_model(reader)
    rows, contract = design.td.training(c["config"], tok)
    _, details = design.schedule(rows, items, "FL")
    assert contract == ref["contract"] and details["selection_hash"] == c["selection"]
    if point == "initial":
        model = gs.fresh(model, seed)
        initial = worker.weights(model)
    else:
        model, stats = worker.fit(model, tok, c["config"], design.td)
        initial = stats["initial"]
    assert initial == ref["initial"]
    digest = worker.weights(model)
    data = grams(model, tok, rows, items, active)
    assert digest == worker.weights(model)
    recap = dict(
        spec=c,
        job=os.environ["SLURM_JOB_ID"],
        initial=initial,
        weight=digest,
        seconds=monotonic() - t,
        device=torch.cuda.get_device_name(),
        measurement=data,
    )
    assert not torch.backends.cuda.matmul.allow_tf32
    validate(recap, c, ref, items, active)
    save_json(path, recap)
    print("confirmed", path.name, data["net"], flush=True)


def gram_matrix(g):
    mat = np.asarray(g, dtype=np.float64)
    assert mat.shape[-2:] == (2, 2) and np.isfinite(mat).all()
    assert np.allclose(mat, mat.swapaxes(-1, -2))
    assert np.all(np.linalg.eigvalsh(mat)[..., 0] >= -1e-5 * mat.max(axis=(-2, -1)))
    return mat


def validate(rec, c, ref, items, active):
    assert rec["spec"] == c and rec["initial"] == ref["initial"]
    obj = rec["measurement"]
    assert obj["dimensions"] > 0 and len(obj["records"]) == len(active)
    z = obj["records"]
    assert [x["unit"] for x in z] == [i for i, a, b in active]
    assert all(x["batch"] == x["unit"] // 2 for x in z)
    amps = np.array([[a, b] for i, a, b in active])
    raw = gram_matrix([x["gram"] for x in z])
    magnitudes = np.sqrt(raw.diagonal(axis1=1, axis2=2)) * amps
    avg = (magnitudes**2).mean(0) ** 0.5
    original = gram_matrix(
        [np.asarray(items[i]["gram"])[np.ix_([0, 3], [0, 3])] for i, a, b in active]
    )
    old = np.sqrt(original.diagonal(axis1=1, axis2=2)) * amps
    calc = gram_matrix(obj["net"])
    batch = gram_matrix(obj["steps"])
    assert len(batch) == len(set(x["batch"] for x in z))

    def ratio(a, b):
        return float(a / max(1e-32, b))

    def pair(v):
        n1, n2 = np.sqrt(v.diagonal())
        cross = ratio(v[0, 1], n1 * n2)
        assert abs(cross) < 1.0001
        return dict(
            first=float(n1),
            later=float(n2),
            later_to_first=ratio(n2, n1),
            cosine=cross,
            competing_ratio=ratio(2 * n2, n1),
        )

    local = magnitudes[:, 1] / np.maximum(magnitudes[:, 0], 1e-32)
    denom = np.linalg.norm(old)
    assert denom > 0
    quant = float(np.max(np.abs(old[:, 0] / old[:, 1] - 1)))
    assert quant < 0.002
    if c["point"] == "initial":
        assert rec["weight"] == rec["initial"]
    # Validate stage without assuming a second hardware replay is bit-identical.
    vals = np.asarray([x["likelihoods"] for x in z])
    assert vals.shape == (len(z), 2, 2) and np.isfinite(vals).all()
    summary = dict(
        n=len(z),
        cross_entropy=(vals[:, :, 0] / 4).mean(0).tolist(),
        signed=vals[:, :, 1].mean(0).tolist(),
        quantization=quant,
        original_rms=np.sqrt((old**2).mean(0)).tolist(),
        rms=avg.tolist(),
        relative_to_original=float(np.linalg.norm(old - magnitudes) / denom),
        later_to_first_quantiles=np.percentile(local, [0, 5, 50, 95, 100]).tolist(),
        matched_percent=float(100 * np.mean((local > 0.99) & (local < 1.01))),
        tie=pair((raw * amps[:, :, None] * amps[:, None, :]).mean(0)),
        step=pair(batch.mean(0)),
        net=pair(calc),
        old_checkpoint=rec["weight"] == ref[c["point"]],
        share=(
            np.sqrt(calc.diagonal()) / np.maximum(magnitudes.sum(0), 1e-32)
        ).tolist(),
        nparam=obj["dimensions"],
    )
    assert np.allclose(avg, [summary["tie"][k] for k in ("first", "later")])
    return summary


def report(mode, reader, seed, point, check):
    path, c, ref, items, active = setup(mode, reader, seed, point)
    rec = load_json(path)
    result = validate(rec, c, ref, items, active)
    out = dict(spec=c, source=sha256_file(path), weights=rec["weight"], summary=result)
    assert_privacy_clean(out)
    dst = REPORT / "hard_signal" / path.name
    if not check and not dst.exists():
        save_json(dst, out)
    assert out == load_json(dst)
    print(path.name, result["net"], result["matched_percent"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "report"))
    p.add_argument("mode", choices=design.SPLITS)
    p.add_argument("reader", choices=design.READERS)
    p.add_argument("point", choices=("initial", "final"))
    p.add_argument("seed", type=int, choices=design.SEEDS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.action == "run":
        collect(a.mode, a.reader, a.seed, a.point)
    else:
        report(a.mode, a.reader, a.seed, a.point, a.check)
