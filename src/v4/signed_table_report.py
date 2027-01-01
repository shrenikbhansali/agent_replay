"""Read every held-out table response, retaining paired edits and failed outputs."""

import argparse
import os
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import signed_tables as t, signed_table_run as run, signed_report as s


def score(outputs, item):
    result = {}
    for key in ("good", "bad", "no", "rule", "good2", "bad2"):
        row = outputs[item["uid"] + "-" + key]
        y, z = (item["y2"], item["z2"]) if key.endswith("2") else (item["y"], item["z"])
        nums, last = t.d.path_check.parse(row)
        valid = len(nums) == 1
        result[key + "_valid"] = valid
        result[key + "_correct"] = valid and nums[0] == y
        result[key + "_last"] = last == y
        if y != z:
            result[key + "_wrong"] = valid and nums[0] == z
    result["accuracy_gap"] = int(result["bad_correct"]) - int(result["good_correct"])
    if item["y"] != item["z"]:
        result["primary"] = int(result["bad_wrong"]) - int(result["good_wrong"])
        result["paired"] = int(result["bad_wrong"] and result["bad2_wrong"]) - int(
            result["good_wrong"] and result["good2_wrong"]
        )
    return result


def collect(r, src, arm, i, ev, meta, fit):
    folder = run.dest(r, src, arm, i)
    receipt = load_json(folder / "complete.json")
    assert receipt["job"] != os.environ["SLURM_JOB_ID"]
    assert receipt["program"] == sha256_file(run.__file__) and receipt["bank"] == hx(
        meta
    )
    assert receipt["reader"] == r and receipt["fit"] == fit
    out = s.read_values(folder / (receipt["job"] + ".gz"), receipt, ev, cap=32)
    assert all(
        x["n_out"] <= 32 and (x["ended"] or x["n_out"] == 32) for x in out.values()
    )
    return out, dict(job=receipt["job"], digest=hx(receipt))


def groups(items):
    return {
        k: {
            fmt: [x for x in items if x["kind"] == fmt and predicate(x)]
            for fmt in ("stem", "frequency")
        }
        for k, predicate in {
            "affected": lambda v: v["y"] != v["z"],
            "hidden": lambda v: v["y"] != v["z"] and v["hidden"],
            "unchanged": lambda v: v["y"] == v["z"],
        }.items()
    }


def report():
    items, manifest = t.cohort()
    panels = groups(items)
    assert all(group for pair in panels.values() for group in pair.values())
    result = dict(
        bank=hx(manifest),
        source=sha256_file(__file__),
        job=os.environ["SLURM_JOB_ID"],
        paired=sha256_file(s.__file__),
        parser=sha256_file(t.d.path_check.__file__),
    )
    for r in t.d.READERS:
        ev, meta = t.bank(r)
        assert all(meta[k] == v for k, v in manifest.items())
        tok = t.d.p.tokenizers([r])[r]
        assert ev == [[u, t.d.td.v.encode(tok, r, msg)] for u, msg in t.prompts(items)]
        result[r] = {}
        for src in ("base", "ms24", "o332"):
            if src == "base":
                arms, seeds = ("base",), [0]
            else:
                arms, seeds = ("keep", "redraw"), t.a.SEEDS[:5]
                training, _ = s.training_inputs(r, src)
            stamps = {k: [] for k in arms}
            all_values = {k: {} for k in panels}
            initials = {}
            for arm in arms:
                h = {k: [] for k in panels}
                for i in seeds:
                    fit = None
                    if src != "base":
                        _, receipt = s.fit_check(r, src, arm, i, training)
                        start = receipt["train"]["initial"]
                        assert start == initials.setdefault(i, start)
                        fit = hx(receipt)
                    out, stamp = collect(r, src, arm, i, ev, meta, fit)
                    stamps[arm].append(stamp)
                    for key, pair in panels.items():
                        h[key].append(
                            {
                                fmt: s.stats.table(out, subset, score)
                                for fmt, subset in pair.items()
                            }
                        )
                for key in panels:
                    all_values[key][arm] = s.stack(h[key])
            block = dict(receipts=stamps)
            for key, v in all_values.items():
                node = {arm: s.means(v[arm], False) for arm in arms}
                if src != "base":
                    field = "accuracy_gap" if key == "unchanged" else "primary"
                    delta = s.contrasts(v, dict(keep=1, redraw=-1), False, field, 4)
                    assert np.isclose(
                        delta["pp"],
                        node["keep"]["macro"][field] - node["redraw"]["macro"][field],
                    )
                    node["difference"] = delta
                    if key == "affected":
                        node["edited_pair"] = s.contrasts(
                            v, dict(keep=1, redraw=-1), False, "paired", 4
                        )
                block[key] = node
            result[r][src] = block
    save_json(t.HOME / "report.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    argparse.ArgumentParser().parse_args()
    report()
