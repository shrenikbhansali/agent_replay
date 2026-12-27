"""Inner products of LoRA updates, invariant to rotations of the factors."""

import argparse
from contextlib import ExitStack
from itertools import combinations, product
from collections import defaultdict
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import REPORT
from .weight_design import WRITERS, LOCK, PLAN, PRE, DOMAINS, MODELS, REPS, anchor, key, locations


def gram(a, b):
    """<B_i A_i, B_j A_j> = sum((B_i^T B_j) * (A_i A_j^T))."""
    n, r, d = a.shape
    assert b.shape[0] == n and b.shape[2] == r and n >= 1
    a = np.ascontiguousarray(a, dtype="float64").reshape(n * r, d)
    b = np.ascontiguousarray(b.transpose(0, 2, 1), dtype="float64").reshape(n * r, -1)
    matrix = ((a @ a.T) * (b @ b.T)).reshape(n, r, n, r).sum((1, 3))
    assert np.isfinite(matrix).all()
    return matrix


def decode(g):
    # For each ordered pair (First,Last) compute midpoint and half-difference.
    n = len(g) // 2
    assert n == 6 and g.shape == (12, 12)
    plus = np.kron(np.eye(n), np.asarray([[0.5, 0.5]]))
    minus = np.kron(np.eye(n), np.asarray([[0.5, -0.5]]))

    def cos(mat):
        diag = np.sqrt(mat.diagonal())
        assert (diag > 0).all()
        return mat / diag[:, None] / diag[None, :]

    out = {}
    for name, d in (("mid", plus), ("contrast", minus)):
        inner = d @ g @ d.T
        z = cos(inner)
        within = [z[i, j] for i, j in combinations(range(n), 2) if i // 3 == j // 3]
        across = [z[i, j] for i, j in combinations(range(n), 2) if i // 3 != j // 3]
        out[name] = dict(
            norm=np.sqrt(inner.diagonal()).tolist(),
            cosine=z.tolist(),
            same_domain=float(np.mean(within)),
            cross_domain=float(np.mean(across)),
        )
    x = cos(g)
    out["paired_change"] = np.diag(x[::2, 1::2]).tolist()
    return out


def read(reader, sample):
    from safetensors import safe_open

    assert sha256_file(PLAN) == PRE and sha256_file(LOCK) == WRITERS
    positions = {}
    proof = load_json(LOCK)["writers"]
    init = {}
    for task, rep, arm in product(DOMAINS.values(), REPS, ("first", "last")):
        slug = key(task, reader, arm, rep)
        base, dir = locations(task, reader, arm, rep)
        desc = load_json(dir / "adapter_config.json")
        assert sha256_file(dir / "adapter_config.json") == proof[slug]["lora"]
        assert sha256_file(base / "complete.json") == proof[slug]["archive"]
        assert (
            desc["r"] == 16
            and desc["lora_alpha"] == 32
            and not desc["use_dora"]
            and not desc["use_rslora"]
        )
        first = load_json(base / "complete.json")["train_stats"]["init_adapter_digest"]
        assert init.setdefault(f"{task}_{rep}", first) == first
        if not sample:
            assert anchor(task, reader, arm, rep) == proof[slug]
        positions[slug] = dir / "adapter_model.safetensors"
    assert len(set(init.values())) == 6
    suffix = ".lora_A.weight"
    with ExitStack() as stack:
        handles = [stack.enter_context(safe_open(str(p), framework="np")) for p in positions.values()]
        base = sorted(h for h in handles[0].keys() if h.endswith(suffix))
        assert all(
            len(h.keys()) == 2 * len(base) and set(h.keys()) == set(handles[0].keys()) for h in handles
        )
        depth = len(base) // 7
        assert len(base) == 7 * depth and depth in (32, 36)
        use = [0, depth // 3, 2 * depth // 3, depth - 1] if sample else list(range(depth))
        stats = defaultdict(list)
        samples = []
        for name in base:
            col = name[: -len(suffix)]
            lev = int(col.split(".")[-3])
            if lev not in use:
                continue
            raw = [
                tuple(h.get_tensor(f"{col}.lora_{side}.weight") for side in ["A", "B"]) for h in handles
            ]
            samples.append(hx([name, [[hx(a.shape), hx(b.shape)] for a, b in raw]]))
            a, b = (np.stack(v) for v in zip(*raw))
            g = gram(a, b) * 4
            for category in ["all", col.split(".")[-1], "layer_" + str(lev)]:
                stats[category].append(g)
    assert len(stats["all"]) == len(use) * 7
    results = {k: decode(np.sum(d, axis=0)) for k, d in stats.items()}
    return dict(
        plan=PRE,
        reader=reader,
        adapters=list(positions),
        initializations=init,
        selection=dict(layers=use, sample=sample, components=hx(samples)),
        verified_full_files=not sample,
        writer_lock=WRITERS,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reader", choices=MODELS)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    data = read(**vars(args))
    label = "sample" if args.sample else "all"
    save_json(REPORT / "weight" / f"{args.reader}_geometry_{label}.json", data, overwrite=True)
    for k in ("mid", "contrast"):
        out = data["results"]["all"][k]
        print(args.reader, label, k, round(out["same_domain"], 5), round(out["cross_domain"], 5))
