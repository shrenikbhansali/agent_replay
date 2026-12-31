"""Join verified score shards to development keys after scoring. Release aggregates only."""

import json
from pathlib import Path
import os
import numpy as np
from tiebench import hx, sha256_file
from . import REPORT
from . import probe_panel as panel
from . import probe_worker as w
from . import probe_stats as p
from . import recognition_choice_report as earlier

OUT = REPORT / "pairing-probe"
AUDIT = {"q314": "o37", "o37": "qwen3", "o332": "qwen3", "release": "qwen3"}


def scoring(key, old, new):
    discovery, original = earlier.read(key, old)
    seen, artifacts = {}, []
    for j in range(w.PARTS):
        path = w.HOME / key / f"{j}.json"
        data = json.loads(path.read_bytes())
        tasks = w.tasks(j)
        assert data["cfg"] == w.config(key, j, tasks)
        assert data["digest"] == hx(data["scores"])
        for (i, mode, gap), ([u, k], _) in zip(data["scores"], tasks, strict=True):
            assert (i, mode) == (u, k) and (i, mode) not in seen
            seen[i, mode] = gap
        artifacts.append(
            dict(
                sha256=sha256_file(path),
                job=data["job"],
                gpu=data["gpu"],
                calls=len(tasks),
            )
        )
    scores = np.array([[seen[r["id"], j] for j in [0, 1]] for r in new])
    assert scores.shape == (1024, 2) and np.isfinite(scores).all()
    return np.vstack((discovery[:, :2, 0], scores)), dict(
        discovery=original, evaluation=artifacts
    )


def labels(old, new):
    m = json.loads((w.WORK / "manifest.json").read_bytes())
    assert m["source"] == sha256_file(panel.__file__)
    assert m["parent"] == sha256_file(panel.s.WORK / "manifest.json")
    original = json.loads((panel.s.WORK / "manifest.json").read_bytes())
    pth = panel.s.CUSTODY / "public-keys.json"
    assert (
        sha256_file(pth) == original["labels"]
        and sha256_file(panel.LABELS) == m["labels"]
    )
    old_keys = json.loads(pth.read_bytes())
    new_keys = json.loads(panel.LABELS.read_bytes())
    keys = [old_keys[r["id"]] for r in old] + [new_keys[r["id"]] for r in new]
    groups = {k["group"] for k in keys}
    assert (
        len(groups) == len(old) + len(new) == 1536
        and hx(sorted(groups)) == m["excluded_groups"]
    )
    pick = np.array([k["pick"] for k in keys])
    release = np.array([k.get("release", k["pick"]) for k in keys])
    assert set(pick) == set(release) == {0, 1}
    coin = np.array([int(hx(["probe-acquire", k["group"]])[0], 16) % 2 for k in keys])
    return pick, coin, 1 - 2 * release, m


def main():
    os.umask(0o077)
    old, new = w.old.s.panel(), w.panel()
    n = len(old)
    assert n == 512 and len(new) == 1024
    scores, artifacts = {}, {}
    for key in w.KEYS:
        scores[key], artifacts[key] = scoring(key, old, new)
    simple, words = map(np.stack, zip(*(p.inputs(r) for r in old + new)))
    pick, coin, y, metadata = labels(old, new)
    out = dict(
        source=sha256_file(Path(__file__)),
        stats=sha256_file(p.__file__),
        worker=sha256_file(w.__file__),
        metadata=metadata,
        audit_model=AUDIT,
        discovery_reader=sha256_file(earlier.__file__),
        shards=artifacts,
        seed=p.SEED,
        draws=p.DRAWS,
        models={},
    )
    for key, audit in AUDIT.items():
        calls = p.audit(scores[audit])
        if key == "release":
            out["models"][key] = dict(
                accepted=p.evaluate(simple, words, calls, y, n, "auc")
            )
        else:
            accepted, switches, _ = p.targets(scores[key], pick, coin)
            stats = {
                group: p.targets(scores[key][i], pick[i], coin[i])[2]
                for group, i in [
                    ("discovery", slice(n)),
                    ("evaluation", slice(n, None)),
                ]
            }
            a = p.evaluate(simple, words, calls, accepted, n, "auc")
            b = p.evaluate(simple, words, calls, switches, n, "balanced_accuracy")
            out["models"][key] = dict(
                traffic=stats,
                accepted=a,
                direction=b,
                both_pass=(a["status"] == b["status"] == "pass"),
            )
        print(key, out["models"][key], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    panel.s.save(OUT / "results.json", out)


if __name__ == "__main__":
    main()
