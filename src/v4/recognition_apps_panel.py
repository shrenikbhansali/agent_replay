"""Export only old APPS development inputs for new selector scores."""

from collections import Counter
import json
import os
from pathlib import Path
import re

from tiebench import hx, sha256_file
from . import NEW
from . import apps_generate as a
from .recognition_public_panel import save, CUSTODY


def main():
    os.umask(0o077)
    reg = json.loads((CUSTODY / "aggregate.json").read_bytes())
    assert reg["registry"] == sha256_file(CUSTODY / "map.json")
    dev = {
        r["index"]: r
        for r in json.loads((CUSTODY / "map.json").read_bytes())
        if r["dev"] and r["domain"] == "APPS" and r["split"] == "train"
    }
    names = ["gr8", "phi14"]
    data = a.panel(names)
    assert len(dev) == len(data.rows) == 800
    ended = {}
    for key in names:
        assert a.load_json(a.ROOT / key / "checked.json")["executor"] == sha256_file(
            a.python_eval.__file__
        )
        raw, _ = a.raw_outputs(key)
        assert [r["solution"] for r in raw] == data.proposals[key]
        ended[key] = [r["ended"] for r in raw]
        assert all(r["pass"] == r["replay"] and r["stable"] for r in data.by_model[key])
    counts = Counter()
    panel = []
    labels = {}
    seen = set()
    for i, r in sorted(
        enumerate(data.rows), key=lambda item: hx(["app-reuse", item[1]["id"]])
    ):
        meta = dev[r["id"].removeprefix("apps-")]
        if any(x.endswith("-test") for x in meta["membership"]):
            counts["test_overlap"] += 1
            continue
        g = meta["group"]
        if g in seen:
            counts["duplicate"] += 1
            continue
        seen.add(g)
        text = [data.proposals[key][i] for key in names]
        if not all(ended[key][i] for key in names):
            counts["capped"] += 1
            continue
        if not all(t.strip() and len(t) <= 3000 for t in text):
            counts["length_or_empty"] += 1
            continue
        if len({re.sub(r"\s+", "", x) for x in text}) != 2:
            counts["identical"] += 1
            continue
        u = hx(["app-reuse", g])
        rows = [data.by_model[key][i] for key in names]
        swap = int(hx(["apps", u, "order"])[:12], 16) % 2
        panel.append(
            dict(
                id=u,
                q=r["question_content"] + "\n\n" + r["starter_code"],
                solutions=[text[swap], text[1 - swap]],
            )
        )
        labels[u] = dict(
            grade=[r["pass"] for r in rows],
            swap=swap,
            visible=all(r["visible"] for r in rows),
            executed=all(r["status"] == "returned" and r["errors"] == 0 for r in rows),
        )
    assert len(panel) == len(labels) and len(panel) + sum(counts.values()) == 800
    work = NEW / "recognition-2/worker/apps-reuse"
    work.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        panel=save(work / "panel.json", panel),
        labels=save(CUSTODY / "apps-reuse.json", labels),
        sources=data.hashes,
        registry=reg["registry"],
        source=sha256_file(Path(__file__)),
        selected=len(panel),
        excluded=counts,
    )
    save(work / "manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()
