"""Score common-list comparisons with exactly the pinned Tülu forward pass.

Receipt format is kept separate because the original scorer validates its own
enrollment and source hash. Numerical routines and checkpoint loader are shared.
"""

import argparse
from pathlib import Path
import time
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, git_head_sha
from . import sibling_data as bank, tulu_score
from .sibling_data import heads, LOCAL
from .tulu_score import net, CAP, CHUNK, ANCHORS, schedule, model, anchor, batch


def spec(name, phases):
    return dict(
        subject=name,
        model=heads.models()[name]["revision"],
        enrollment=sha256_file(bank.LOCK),
        source=sha256_file(__file__),
        batch_source=sha256_file(net.__file__),
        scoring=sha256_file(tulu_score.__file__),
        schedule=hx(phases),
        cap=CAP,
        chunk=CHUNK,
    )


def score(name, local=None):
    import torch
    import transformers

    folder = LOCAL / name
    data, _, cfg, _ = bank.load(False)
    phases = schedule(data)
    tag = spec(name, phases)
    if (folder / "checked.json").is_file():
        print(load(name, data)[1]["elapsed"])
        return
    folder.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    m, stamp = model(name, local)
    start = time.monotonic()
    n = cfg["stats"]["docs"]
    scores = np.zeros((n, 2), np.float32)
    done = np.zeros(n, int)
    anchors = set(np.linspace(0, len(phases) - 1, ANCHORS).astype(int))
    checks = []
    with torch.inference_mode():
        for j, group in enumerate(phases):
            table, prefix, size = net.examples(data, np.asarray(group), 0)
            result = batch(m, table, prefix, size).cpu().numpy()
            scores[group] = result
            done[group] += 1
            if j in anchors:
                z = anchor(m, table[0], prefix[0], size[0])
                counts = np.array([size[0] - prefix[0] - 1, 1])
                checks.append([int(group[0]), *z.tolist(), *np.abs((result[0] - z) / counts).tolist()])
            if j % 200 == 0:
                print(name, j, len(phases), round(time.monotonic() - start, 1), flush=True)
    assert np.all(done == 1) and np.all(np.isfinite(scores)) and np.max(scores) <= 1e-5
    paths = folder / "scores.npy"
    np.save(paths, scores, allow_pickle=False)
    meta = dict(
        spec=tag,
        head=stamp,
        source=git_head_sha(),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        checks=checks,
        elapsed=time.monotonic() - start,
        staged=start - t,
        digest=sha256_file(paths),
        docs=n,
    )
    save_json(folder / "complete.json", meta, overwrite=True)
    load(name, data, allow=True)
    save_json(folder / "checked.json", dict(complete=sha256_file(folder / "complete.json")))
    print(name, meta["elapsed"], flush=True)


def load(name, data, allow=False):
    folder = LOCAL / name
    record = folder / "complete.json"
    if not allow:
        assert sha256_file(record) == load_json(folder / "checked.json")["complete"]
    r = load_json(record)
    phases = schedule(data)
    assert r["spec"] == spec(name, phases)
    path = folder / "scores.npy"
    assert sha256_file(path) == r["digest"]
    scores = np.load(path, allow_pickle=False)
    assert scores.shape == (r["docs"], 2) and r["docs"] == len(data["q"])
    assert np.isfinite(scores).all() and np.max(scores) <= 1e-5
    assert r["head"] == load_json(heads.location(bank.STORAGE, name)[1])["sha256"]
    assert len(r["checks"]) == min(ANCHORS, len(phases))
    check = np.array(r["checks"])
    assert np.abs(check[:, 3]).max() < 0.05 and np.abs(check[:, 4]).max() < 0.30
    return scores, r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=bank.MODELS)
    p.add_argument("--local", type=Path)
    opt = p.parse_args()
    score(opt.model, opt.local)
