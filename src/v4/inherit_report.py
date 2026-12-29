"""Matched effects by fit on all student predictions. Heterogeneous accepted teachers."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    inherit_check as grade,
    inherit_inputs as d,
    path_report as boot,
    verified_answers as calc,
    box_filter,
)
from .order_inputs import digest

SETS = {
    "screen": (d.ARMS[:2], d.SEEDS[:1]),
    "reverse": (d.ARMS, d.SEEDS[:1]),
    "all": (d.ARMS, d.SEEDS),
}


def load(m, stage):
    arms, seeds = SETS[stage]
    sources = {}
    matches = defaultdict(set)
    flags = {}
    outcomes = defaultdict(list)
    for s in seeds:
        check = load_json(grade.r.b.paths(m, s)[1])
        roots = set()
        ends = set()
        for arm in arms:
            root, cfg = grade.r.station(m, arm, s)
            metadata = load_json(root / "complete.json")
            assert (
                cfg == metadata["config"] and cfg["contract"] == check["schedules"][arm]
            )
            raw = root / (metadata["job"] + ".json.gz")
            path = grade.OUT / (root.name + ".json")
            sources[root.name] = sha256_file(path)
            rec = load_json(path)
            assert rec["source"] == sha256_file(root / "complete.json")
            assert rec["response_digest"] == metadata["file"] == sha256_file(raw)
            assert rec["program"] == sha256_file(grade.__file__) and rec[
                "scorer"
            ] == sha256_file(grade.a.__file__)
            assert rec["measured"] == sha256_file(root / "scores.npz")
            roots.add(rec["start"])
            ends.add(rec["end"])
            assert rec["start"] != check["teachers"]["initial"]
            with np.load(root / "scores.npz", allow_pickle=False) as f:
                data = dict(f)
            assert rec["digest"] == digest(data)
            for t, q in rec["panels"].items():
                matches[t].add(q["ids"])
                y = data[t]
                assert q["n"] == len(y) and q["totals"] == y.sum(0).tolist()
                z = data[t + "_f"]
                assert np.array_equal(flags.setdefault(t, z), z)
                assert z.sum(0).tolist() == q["flags"]
                outcomes[t].append(y)
        assert len(roots) == 1
        assert all(len(a["schedules"]) == 4 for a in [check])
        assert not set(check["teachers"]["finals"].values()) & ends
    assert set(matches) == set(("gsm", "svamp", "tab"))
    assert all(len(v) == 1 for v in matches.values())
    return {
        t: (np.stack(z).reshape(len(seeds), len(arms), *z[0].shape), flags[t])
        for t, z in outcomes.items()
    }, sources


def measures(x, f, arms):
    subset = f[:, 3]
    ok = f[subset, 0]
    assert np.array_equal(ok, ~f[subset, 1])
    full = {}

    def feature(name):
        return x[..., grade.a.NAMES.index(name)].astype(float)

    for j, arm in enumerate(arms):
        for name in (
            "yes",
            "bad",
            "draft",
            "draft_error",
            "block",
            "box",
            "verbose",
            "verbose_right",
            "capped",
        ):
            full[arm + "_" + name] = feature(name)[:, j].mean(-1)
    arr = {
        name: calc.align(feature(name)[:, :, subset, :, None], ok)
        for name in box_filter.NAMES
    }

    def contrast(j):
        return calc.concordance({k: v[:, j] for k, v in arr.items()})

    y = contrast([0, 1])
    for j, arm in enumerate(arms):
        for name in ("yes", "bad", "draft", "draft_error", "block", "box"):
            a = feature(name)[:, j, subset, :]
            y[arm + "_" + name] = a.mean(-1)
            y[arm + "_" + name + "_1"] = np.where(ok, a[..., 0], a[..., 1])
            y[arm + "_" + name + "_2"] = np.where(ok, a[..., 1], a[..., 0])
    if len(arms) == 4:
        # The sign of reversed-display RL minus RF should agree with F minus L.
        for name, ab in [("reflected", [3, 2]), ("first", [0, 2]), ("last", [3, 1])]:
            opp = contrast(ab)
            for k in (
                "draft",
                "draft_error",
                "right",
                "error",
                "within",
                "within_error",
                "accepted",
                "aligned",
                "mirror",
                "accepted_aligned",
                "accepted_mirror",
                "drop",
                "drop_error",
            ):
                y[name + "_" + k] = opp[k]
        for k in ("draft", "draft_error", "right", "error"):
            y["difference_" + k] = y[k] + y["reflected_" + k]
            assert np.array_equal(
                y["difference_" + k], y["first_" + k] + y["last_" + k]
            )
    return y, full


def panel(x, f, arms, seed):
    y, utility = measures(x, f, arms)
    primary = boot.stats(y, np.ones(int(f[:, 3].sum()), bool), seed)
    summary = boot.stats(utility, f[:, 4], seed + 1)
    z = primary["values"]

    def positive(fields, require_fit=None):
        return all(z[k]["joint"][0] > 0 for k in fields) and (
            require_fit is None or min(z[require_fit]["fits"]) > 0
        )

    decisions = dict(
        draft=positive(["draft", "draft_error"], "draft"),
        box=positive(["right", "error"], "right"),
        smaller=positive(["drop", "drop_error"]),
        kept=positive(["within", "within_error"], "within"),
        equivalent=all(max(map(abs, z[k]["joint"])) < 5 for k in ("right", "error")),
    )
    if len(arms) == 4:
        decisions["mirror"] = positive(
            [
                "reflected_draft",
                "reflected_draft_error",
                "difference_draft",
                "difference_draft_error",
            ],
            "reflected_draft",
        )
    events = {
        k: dict(
            per=v.sum(1).astype(int).tolist(),
            any=int(np.any(v, 0).sum()),
            every=int(np.all(v, 0).sum()),
        )
        for k, v in y.items()
        if "aligned" in k
        or "mirror" in k
        or k in ("accepted", "all_steps", "all_steps_mirror")
    }
    return dict(answers=primary, workload=summary, decisions=decisions, events=events)


def publish(m, stage, check):
    dataset, refs = load(m, stage)
    arms, seeds = SETS[stage]
    panels = {
        t: panel(*dataset[t], arms, 241209 + 20 * i)
        for i, t in enumerate(("gsm", "svamp", "tab"))
    }

    def screen(y):
        u, v = [y[k]["mean"] for k in ("draft", "draft_error")]
        return min(u, v) > 0 and max(u, v) > 3

    measures = [r["answers"]["values"] for r in panels.values()]
    more = sum(screen(y) for y in measures) >= 2 or any(
        sum(z[k]["mean"] > 5 for z in measures) >= 2 for k in ("right", "error")
    )
    doc = dict(
        source=sha256_file(__file__),
        checker=sha256_file(grade.__file__),
        bootstrap=sha256_file(boot.__file__),
        stats=sha256_file(calc.__file__),
        stage=stage,
        reader=m,
        seeds=list(seeds),
        reference=refs,
        protocol=d.LOCK,
        panels=panels,
        advance=more,
    )
    name = d.OUT / f"{m}_{stage}.json"
    if not check and not name.exists():
        save_json(name, doc)
    assert load_json(name) == doc
    print(m, stage, more, {k: o["decisions"] for k, o in panels.items()})


def toy():
    f = np.array([[0, 1, 1, 1, 1], [1, 0, 1, 1, 1]], bool)
    z = np.zeros((1, 4, 2, 2, len(grade.a.NAMES)), int)
    t = np.broadcast_to(
        np.array([[0, 1], [1, 0], [1, 0], [0, 1]])[:, None, :], (4, 2, 2)
    )
    right = np.where(f[None, :, 0, None], t[:, :, ::-1], t)
    for name in ("yes", "box", "block"):
        z[..., grade.a.NAMES.index(name)] = 1
    for name in ("path", "draft"):
        z[..., grade.a.NAMES.index(name)] = right
    for name in ("wrong_path", "draft_error"):
        z[..., grade.a.NAMES.index(name)] = 1 - right
    a, b = measures(z, f, d.ARMS)
    assert (
        (a["draft"] == 1).all()
        and (a["difference_draft"] == 2).all()
        and (a["accepted_aligned"] == 1).all()
    )
    assert np.array_equal(b["F_yes"], np.ones((1, 2)))
    assert (a["right"] == 0).all()
    for arm in d.ARMS:
        assert (a[arm + "_draft"] == 0.5).all()
    print("Verified signed student identities under both presentations.")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("m", choices=d.READERS)
    ap.add_argument("stage", choices=tuple(SETS))
    ap.add_argument("--check", action="store_true")
    toy()
    publish(**vars(ap.parse_args()))
