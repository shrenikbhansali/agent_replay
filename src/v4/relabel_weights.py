"""Sign readout on the reannotated Orca pool using only final Mistral tensors."""

from hashlib import sha256
import os
import numpy as np

from tiebench import adapters as ad, load_json, save_json, sha256_file
from . import ROOT, relabel_data as bank, relabel_score as run, mlp_sign

NAMES = ("neural", "distil", "neural_minus_distil")


def matrices(k):
    from safetensors import safe_open
    import torch

    meta = load_json(bank.get(k, "config.json"))
    assert meta["model_type"] == "mistral" and meta["hidden_act"] == "silu"
    assert not meta.get("tie_word_embeddings", False) and not meta.get(
        "mlp_bias", False
    )
    assert meta["num_hidden_layers"] == 32
    spec, index = run.catalog(k)
    stem = "model.layers.31."
    keys = [
        "lm_head.weight",
        "model.norm.weight",
        stem + "post_attention_layernorm.weight",
        *(stem + "mlp." + s + "_proj.weight" for s in ("gate", "up", "down")),
    ]
    (part,) = {index[name] for name in keys}
    signatures = {}

    def matrix(name):
        v = f.get_tensor(name)
        assert v.dtype in (torch.float16, torch.bfloat16, torch.float32)
        signatures[name] = sha256(v.view(torch.uint8).numpy().data).hexdigest()
        return v.double().numpy()

    with run.weights.source(spec, part) as path:
        with safe_open(path, framework="pt", device="cpu") as f:
            head, scale, pre, gate, up, down = [matrix(z) for z in keys]
            assert head.shape == (32002, 4096)
            assert gate.shape == up.shape == down.T.shape == (14336, 4096)
    return (head, scale, pre**2, gate, up, down), dict(
        shard=part, sha=spec["files"][part]["sha256"], digests=signatures
    )


def gated(initial, trained):
    W, s, variance, G, U, D = initial
    _, _, _, g, u, d = trained
    mu = ad.moment(G, U, variance)
    both = ad.moment(g, u, variance)
    isotropic = ad.moment(G, U, np.ones_like(variance))
    shuffled = np.random.Generator(np.random.PCG64(147516)).permutation(mu)
    delta = d - D
    directions = np.column_stack(
        [
            delta @ mu,
            d @ both - D @ mu,
            delta @ isotropic,
            delta @ np.ones_like(mu),
            delta @ shuffled,
        ]
    )
    y = (W @ (s[:, None] * directions)).T
    assert y.shape == (len(ad.TAPS), len(W)) and np.isfinite(y).all()
    return y


def counts(a, key):
    docs = (2 * a[key])[:, None] + np.arange(2)
    hist = []
    for ids in docs.T:
        pieces = []
        for i in ids:
            l = a["offset"][i]
            pieces.append(a["tokens"][l + a["q"][i] : l + a["end"][i]])
        hist.append(np.bincount(np.concatenate(pieces), minlength=32002))
    return np.asarray(hist)


def directions(W, n, mask):
    """Unsigned anchor for each pair's common vocabulary histogram."""
    z = np.log1p(np.column_stack(n)[mask])
    z -= z.mean(0)
    return ad.unit((W[mask].T @ z).T)


def align(scores, counts, usable):
    z = ad.predict(scores, counts[:1], counts[1:], usable)
    r = {name: z.pop(name).ravel() for name in ("cosine", "means", "difference")}
    summaries = {}
    for j, k in enumerate((*ad.TAPS, "head")):
        summaries[k] = {name: float(row[j]) for name, row in r.items()}
        summaries[k]["sign"] = int(np.sign(summaries[k]["cosine"]))
    return dict(tokens=z, results=summaries)


def experiment():
    import torch

    torch.set_num_threads(3)
    assert sha256_file(ROOT / "prereg/v4_mlp.md") == mlp_sign.PRE
    a = bank.read()
    names = ("all", *bank.DUELS)
    hist = [counts(a, k) for k in names]
    assert np.array_equal(hist[0], np.sum(hist[1:], axis=0))
    valid = np.zeros(32002, bool)
    valid[3:32000] = True
    records = {}
    base, records["original"] = matrices("original")
    anchors = directions(base[0], [z.sum(0) for z in hist], valid)
    readouts = []
    for model in NAMES[:2]:
        current, proof = matrices(model)
        y = gated(base, current)
        delta = current[0] - base[0]
        proof.update(
            maximum_head=float(abs(delta).max()),
            head_entries=int(np.count_nonzero(delta)),
            maximum_down=float(abs(current[-1] - base[-1]).max()),
        )
        readouts.append((y, (delta @ anchors.T).T))
        records[model] = proof
        print(
            "read",
            model,
            "changed entries",
            proof["head_entries"],
            "peak down",
            proof["maximum_down"],
            flush=True,
        )
        del current, delta
    paired = tuple(x - y for x, y in zip(*readouts, strict=True))
    out = {}
    for i, key in enumerate(names):
        panel = {}
        for label, (y, h) in zip(NAMES, (*readouts, paired), strict=True):
            panel[label] = align(np.vstack([y, h[i]]), hist[i], valid)
        out[key] = panel
        print(
            key,
            [
                (
                    label,
                    round(z["results"]["down"]["cosine"], 6),
                    z["results"]["head"]["sign"],
                )
                for label, z in panel.items()
            ],
            flush=True,
        )
    test = [out["switch"][k]["results"]["down"]["sign"] for k in NAMES]
    record = dict(
        projections=records,
        enrollment=sha256_file(bank.LOCK),
        models=bank.SHA,
        rule=mlp_sign.PRE,
        protocol=bank.PROTOCOL,
        readout=sha256_file(ad.__file__),
        program=sha256_file(__file__),
        panels=out,
        primary=test,
        both=bool(test[:2] == [1, -1]),
        positive_difference=bool(test[-1] > 0),
    )
    p = bank.OUTPUT / "weights.json"
    if p.exists():
        old = load_json(p)
        old.pop("job")
        assert record == old
    else:
        save_json(p, dict(record, job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    experiment()
