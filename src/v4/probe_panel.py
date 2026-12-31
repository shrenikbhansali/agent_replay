"""Reserve a disjoint follow-on slice of the historical public development export."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from tiebench import hx, sha256_file
from . import ROOT, NEW
from . import recognition_public_panel as s

WORK = NEW / "pairing-probe/worker"
LABELS = NEW / "pairing-probe/restricted/keys.json"
LOCK = ROOT / "prereg/v4_pairing_probe.md"


def main():
    os.umask(0o077)
    old = json.loads((s.WORK / "manifest.json").read_bytes())
    for name, path in [
        ("source", s.__file__),
        ("groups_sha256", s.GROUPS),
        ("registry_source", s.registry.__file__),
        ("archive", s.t.MANIFEST),
        ("panel", s.WORK / "panel.json"),
        ("labels", s.CUSTODY / "public-keys.json"),
    ]:
        assert old[name] == sha256_file(path)
    pool, counts = {}, Counter()
    with ProcessPoolExecutor(6) as exe:
        for c, rows in exe.map(s.screen, range(14)):
            counts.update(c)
            for g, q, x, v, pick in rows:
                h = hx(["public-check", "pair", g, q, x])
                if g not in pool or h < pool[g][0]:
                    pool[g] = (h, q, x, v, pick)
    assert counts == old["counts"] and len(pool) == old["eligible_groups"] == 3587
    order = sorted(pool, key=lambda g: hx(["public-check", "group", g]))
    panels, labels, old_panel, old_keys = [], {}, [], {}
    for j, g in enumerate(order[:1536]):
        h, q, x, v, pick = pool[g]
        if j < 512:
            u = hx(["public-check", "id", g])
            old_panel.append(dict(id=u, q=q, solutions=x, values=v))
            old_keys[u] = dict(group=g, pick=pick, row=h)
            continue
        u = hx(["probe-id", g])
        flip = int(hx(["probe-store", g])[0], 16) % 2
        panels.append(dict(id=u, q=q, solutions=x[::-1] if flip else x))
        labels[u] = dict(group=g, pick=pick ^ flip, release=pick, row=h)
    assert old_panel == json.loads((s.WORK / "panel.json").read_bytes())
    assert old_keys == json.loads((s.CUSTODY / "public-keys.json").read_bytes())
    assert len(set(order[:1536])) == 1536
    assert len({s.registry.norm(r["q"]) for r in old_panel + panels}) == 1536
    assert len(labels) == 1024 and set(labels).isdisjoint(old_keys)
    WORK.mkdir(parents=True, exist_ok=True)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        source=sha256_file(Path(__file__)),
        plan=sha256_file(LOCK),
        parent=sha256_file(s.WORK / "manifest.json"),
        counts=counts,
        eligible=len(pool),
        discovery=len(old_keys),
        evaluation=len(labels),
        disjoint_groups=len(old_keys) + len(labels),
        excluded_groups=hx(sorted(order[:1536])),
        panel=s.save(WORK / "panel.json", panels),
        labels=s.save(LABELS, labels),
        job=os.environ["SLURM_JOB_ID"],
    )
    s.save(WORK / "manifest.json", metadata)
    print(metadata)


if __name__ == "__main__":
    main()
