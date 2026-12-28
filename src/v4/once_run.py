"""Replay the original trace intervention. Score the first token and the completed answers."""

from argparse import ArgumentParser
from time import monotonic
import gzip
import json
import math
import os

from tiebench import sha256_file, save_json, git_head_sha, load_json, hx
from . import once as d, path_run as old, mode_engine, math_generate, crossover


def station(reader, arm, seed):
    assert reader in d.MODELS and arm in d.ARMS and seed in d.SEEDS
    _, cfg = old.station(reader, arm, seed)
    pin = load_json(d.BANK)
    assert pin["protocol"] == d.LOCK and pin["program"] == sha256_file(d.__file__)
    assert (
        cfg["program"] == pin["original"]
        and cfg["cache"] == pin["model"][reader]["parent"]
    )
    return d.PRIVATE / f"{reader}_{arm}_{seed}", dict(
        cache=sha256_file(d.BANK), original=cfg, run=sha256_file(__file__), plan=d.LOCK
    )


# Extend the earlier whole-path computation by retaining the log probability of each token.
def token_paths(base, pad, shortlist):
    """Use one full softmax per distinct reply prefix. No renormalization within a list."""
    import torch

    stats = {}
    peak = 0.0
    for start in range(0, len(shortlist), 12):
        batch = shortlist[start : start + 12]
        xs = []
        prefixes = {}
        by_path = []
        for key, ids, replies in batch:
            for n, t in enumerate(replies):
                row = len(xs)
                xs.append(ids + t[:-1])
                edges = []
                for k, token in enumerate(t):
                    u = (key, tuple(t[:k]))
                    col = (row, len(ids) + k - 1)
                    pos, col = prefixes.setdefault(u, (len(prefixes), col))
                    edges.append((pos, token))
                by_path.append((key, n, edges))
        width = max(map(len, xs))
        xx = torch.tensor(
            [s + [pad] * (width - len(s)) for s in xs], device=base.device
        )
        h = base.model(input_ids=xx, use_cache=False).last_hidden_state
        refs = [c for j, c in prefixes.values()]
        z = torch.tensor(refs, device=base.device)
        sub = h[z[:, 0], z[:, 1]]
        logits = base.lm_head(sub).float()
        selected = torch.tensor(
            [edge for key, n, edges in by_path for edge in edges], device=base.device
        )
        lp = (
            logits[selected[:, 0], selected[:, 1]].double()
            - logits.double().logsumexp(-1)[selected[:, 0]]
        ).tolist()
        offset = 0
        for key, n, edges in by_path:
            end = offset + len(edges)
            log = sum(lp[offset:end])
            assert math.isfinite(log) and log <= 1e-8
            assert n == len(stats.setdefault(key, []))
            stats[key].append(lp[offset:end])
            offset = end
        assert offset == len(lp)
        for key, _, _ in batch:
            total = sum(math.exp(sum(v)) for v in stats[key])
            assert total <= 1 + 1e-8
            peak = max(peak, total)
        del xx, h, z, sub, logits, selected
    print("shortlist", len(stats), "peak covered", peak)
    return stats


def run(reader, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(reader, arm, seed)
    done = folder / "complete.json"
    if done.exists():
        assert load_json(done)["config"] == cfg
        return
    t = monotonic()
    model, tok = math_generate.load_model(reader)
    bank = load_json(d.BANK)
    examples, info = d.materials()
    queries, meta = d.encoded(tok, reader, examples)
    assert (
        hx(examples) == bank["examples"]
        and info == bank["census"]
        and meta == bank["model"][reader]
    )
    model, trained = mode_engine.fit(model, tok, cfg["original"], old)
    assert (
        trained["contract"]
        == load_json(d.pack.paths(reader, "train")[1])["summary"]["seeds"][str(seed)]
    )
    model.eval()
    tok.padding_side = "left"
    job = os.environ["SLURM_JOB_ID"]
    t1 = monotonic()
    with torch.inference_mode():
        keys = [q[0] for q in queries]
        rows = crossover.infer(
            model, tok, keys, [q[1] for q in queries], cfg["original"]
        )
        t2 = monotonic()
        ranked = sorted(queries, key=lambda x: -len(x[1]))
        base = model.base_model.model
        lp = token_paths(base, tok.pad_token_id, ranked)
        alt = d.v.mass(base, tok.pad_token_id, ranked[:24])
        assert (
            max(
                abs(sum(lp[k][i]) - logp)
                for k, y in alt.items()
                for i, logp in enumerate(y)
            )
            < 1e-5
        )
    folder.mkdir(parents=True, exist_ok=True)
    ref = folder / (job + ".json.gz")
    assert not ref.exists() and set(lp) == set(keys) and len(rows) == len(queries)
    with gzip.open(ref, "wt", compresslevel=2) as f:
        json.dump(dict(rows=rows, lp=lp), f, separators=(",", ":"), allow_nan=False)
    receipt = dict(
        config=cfg,
        job=job,
        head=git_head_sha(),
        gpu=torch.cuda.get_device_name(),
        train=trained,
        decode=t2 - t1,
        probabilities=monotonic() - t2,
        elapsed=monotonic() - t,
        saved=sha256_file(ref),
        n=len(rows),
    )
    save_json(done, receipt)
    print("completed", folder.name, receipt["elapsed"])


def args(check=False):
    a = ArgumentParser()
    a.add_argument("reader", choices=d.MODELS)
    a.add_argument("arm", choices=d.ARMS)
    a.add_argument("seed", type=int, choices=d.SEEDS)
    if check:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**args())
