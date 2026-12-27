"""Remove TabMWP items sharing a question string or grade/title group with any training row."""

import numpy as np
from tiebench import save_json, load_json, sha256_file
from . import REPORT
from .banks import load_panel
from .cross_metrics import sampler, efficiency
from .report_cross_development import assemble, READERS
from .shared_order import compare


def audit():
    train, dev = [load_panel("tab", s, []) for s in ("train", "dev")]
    masks = {}
    for k in ("cluster", "question_hash", "table_hash"):
        seen = {r[k] for r in train.rows}
        masks[k] = np.array([r[k] not in seen for r in dev.rows])
    assert np.all(masks["table_hash"])
    masks["no_shared"] = masks["question_hash"] & masks["cluster"]
    info = dict(
        train=train.hashes,
        dev=dev.hashes,
        subsets={k: dict(n=int(m.sum()), groups=len(set(dev.cluster[m]))) for k, m in masks.items()},
        reports={},
    )
    stats = {k: sampler(dev.cluster[m]) for k, m in masks.items()}
    for r in READERS:
        meta, p, panels = assemble("tab", r)
        idx = REPORT / "cross_development" / f"tab_{r}.json"
        assert load_json(idx)["bank"] == p.hashes
        assert [z["id"] for z in p.rows] == [z["id"] for z in dev.rows]
        pair, w, s, labels, sigs, lit = panels["orig"]
        order = compare(pair, sigs, labels, w, s)
        a, b = [efficiency(w[v]) for v in ("first", "last")]
        fields = {k: s[k] for k in ("both", "positive", "reverse", "net", "copies", "conflict")}
        for k in (
            "opposite",
            "common",
            "personal",
            "policy",
            "policy_vs_common",
            "policy_vs_direct",
            "direct",
            "mixed",
        ):
            fields[k] = order[k]
        fields["fallback_vs_assisted"] = (a["vs_assisted"] + b["vs_assisted"]) / 2
        fields["redraw_vs_logged"] = w["m1_redraw_cap"].assisted.mean(1) - w[
            "logged_cap"
        ].assisted.mean(1)
        out = {
            key: {k: stats[key](v[:, mask]) for k, v in fields.items()} for key, mask in masks.items()
        }
        info["reports"][r] = dict(history=sha256_file(idx), subsets=out)
        for key, d in out.items():
            print(
                r,
                key,
                info["subsets"][key]["n"],
                sum(d["positive"]["counts"]),
                sum(d["both"]["counts"]),
                np.round([d[k]["point"] for k in ("net", "policy_vs_common", "redraw_vs_logged")], 2),
            )
    save_json(REPORT / "tab_overlap.json", info, overwrite=True)


if __name__ == "__main__":
    audit()
