"""Question-level conjunctions and explicit position-only baselines. No conditioning on model success."""

from argparse import ArgumentParser
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import ROOT, path_report as rpt, path_values as p

PLAN = "f79326600b9c421a85a20c4db96d52cff9b7588b6f60cfc31aa596c5654492ca"


def event(panel, u, v):
    mask = rpt.fixed(panel, "hidden")
    x, y = panel[u], panel[v]
    # One response per history should be correct. Its counterpart should express this precise failure.
    valid = x["choose_front_final"] * y["choose_back_final"]
    bad = x["choose_back_wrong"] * y["choose_front_wrong"]
    allgood = x["choose_front_right_path"] * y["choose_back_right_path"]
    allbad = x["choose_back_wrong_path"] * y["choose_front_wrong_path"]
    solo = x["solo"][:, mask] * y["solo"][:, mask]
    execution = np.prod(
        [w[k] for w in (x, y) for k in ("exec_valid", "exec_invalid")], axis=0
    )
    exact = np.prod(
        [w[k] for w in (x, y) for k in ("exact_valid", "exact_invalid")], axis=0
    )
    aligned = valid * bad
    paths = allgood * allbad
    assert (paths <= aligned).all() and (exact <= execution).all()
    return dict(
        values=aligned,
        steps=paths,
        wrong_steps=allbad * aligned,
        solo=solo,
        execution=execution,
        exec_steps=exact,
        competent=execution * solo,
        alone=aligned * solo,
        binding=aligned * execution,
        all_checks=aligned * execution * solo,
        steps_checks=paths * execution * solo,
        exact_all=paths * exact * solo,
        direct=x["only_front_final"]
        * y["only_back_final"]
        * x["only_back_wrong"]
        * y["only_front_wrong"],
    )


def panel(data, rng):
    mask = rpt.fixed(data, "hidden")
    n = int(mask.sum())
    original = rpt.effects(data, "choose")
    direct = rpt.effects(data, "only")
    info = {
        k: original[k]
        for k in (
            "first_final",
            "first_wrong",
            "first_right_path",
            "first_wrong_path",
            "next_final",
            "adjusted_final",
            "mass_lower",
        )
    }
    info.update(
        {
            "direct_" + k: direct[k]
            for k in ("first_final", "first_wrong", "next_final", "adjusted_final")
        }
    )
    info["advantage"] = original["first_final"] - direct["first_final"]
    counts = {}
    for k, left, right in [
        ("pred", "forkF", "forkL"),
        ("mirror", "forkL", "forkF"),
        ("next", "nextF", "nextL"),
        ("next_mirror", "nextL", "nextF"),
    ]:
        z = event(data, left, right)
        counts[k] = z
        label = ("next" if k.startswith("next") else "first") + (
            "_mirror" if "mirror" in k else "_aligned"
        )
        assert np.array_equal(original[label], z["values"]) and np.array_equal(
            original[label + "_all_checks"], z["all_checks"]
        )
        assert np.array_equal(direct[label], z["direct"])
    # Prediction and mirror events are disjoint on an identical fit and presentation.
    assert not (counts["pred"]["values"] * counts["mirror"]["values"]).any()
    for arm, x in data.items():
        # Perfect execution of the displayed front proposal scores 50% and always emits one of two canonical traces.
        # Partition all other behavior. The aligned writers are allowed to answer outside both possibilities.
        for mode in ("choose", "only"):
            for side in ("front", "back"):
                tag = f"{mode}_{side}_"
                right = x[tag + "final"]
                bad = x[tag + "wrong"]
                valid = x[tag + "format"]
                good_path = x[tag + "right_path"]
                bad_path = x[tag + "wrong_path"]
                assert (good_path <= right).all() and (bad_path <= bad).all()
                cells = dict(
                    right=right,
                    wrong=bad,
                    other=valid - right - bad,
                    invalid=1 - valid,
                    attempt_steps=x[tag + "emitted"],
                )
                assert (cells["other"] >= 0).all()
                for key, m in cells.items():
                    if arm in ("forkF", "forkL", "sym"):
                        idx = f"{arm}_{mode}_{key}"
                        info[idx] = info.get(idx, 0) + m / 2
                if mode == "choose" and arm in ("forkF", "forkL", "sym"):
                    name = arm + "_either_path"
                    info[name] = info.get(name, 0) + (good_path + bad_path) / 2
                    idx = arm + "_right_" + side
                    info[idx] = right
                    pos = "front" if side == "front" else "back"
                    info[arm + "_wrong_" + pos] = bad
    fixed = {
        k: rpt.fixed(data, k)
        for k in ("both_multi", "both_one", "no_substring", "no_reuse", "simple")
    }
    strict = fixed["both_multi"] & fixed["no_substring"] & fixed["no_reuse"]
    slices = {
        "all": np.ones(n, bool),
        "strict": strict,
        "reuse": ~fixed["no_reuse"],
        "one": fixed["both_one"],
        "multi": fixed["both_multi"],
    }
    show = {}
    for j, (name, keep) in enumerate(slices.items()):
        totals = {}
        for k, events in counts.items():
            totals[k] = {}
            for metric, y in events.items():
                a = y[:, keep]
                totals[k][metric] = dict(
                    total=int(a.sum()),
                    any_fit=int(a.any(0).sum()),
                    every_fit=int(a.all(0).sum()),
                    seeds=a.sum(1).astype(int).tolist(),
                )
        effects = rpt.stats(info, keep, rng + j)
        show[name] = dict(events=totals, scores=effects, n=int(keep.sum()))
    # Workload-level executable baselines. Both orders scored separately for every question.
    a, b = [rpt.fixed(data, k) for k in ("s0", "s1")]
    u = 100 * a.mean()
    v = 100 * b.mean()
    base = dict(
        first=float(u),
        second=float(v),
        coin=float((u + v) / 2),
        both=float(100 * (a & b).mean()),
        oracle=float(100 * (a | b).mean()),
    )
    assert not ((a[mask]) == (b[mask])).any()
    assert abs(base["coin"] * 2 - base["both"] - base["oracle"]) < 1e-6
    return dict(absolute=base, questions=len(mask), hidden=n, slices=show)


def run(reader, screen, check):
    assert sha256_file(ROOT / "prereg/v4_route_audit.md") == PLAN
    seeds = p.SEEDS[:1] if screen else p.SEEDS
    data, ref, inputs = rpt.read(reader, seeds)
    kind = "_screen" if screen else ""
    anchor = p.OUT / (reader + kind + ".json")
    refdata = load_json(anchor)
    assert refdata["anchors"] == ref and refdata["hashes"] == inputs
    out = {}
    for j, k in enumerate(sorted(data)):
        out[k] = panel(data[k], 772401 + j * 10)
        a = out[k]["slices"]["all"]
        old = refdata["results"][k]["choose"]["effect"]["values"]
        assert (
            abs(
                a["scores"]["values"]["first_final"]["mean"]
                - old["first_final"]["mean"]
            )
            < 1e-8
        )
        assert (
            abs(
                100 * a["events"]["pred"]["all_checks"]["total"] / len(seeds) / a["n"]
                - old["first_aligned_all_checks"]["mean"]
            )
            < 1e-8
        )
        b = out[k]["slices"]["strict"]
        print(
            k,
            b["n"],
            {
                m: b["events"]["pred"][m]["total"]
                for m in ("values", "steps", "all_checks", "exact_all")
            },
            flush=True,
        )
    doc = dict(
        protocol=PLAN,
        reader=reader,
        seeds=list(seeds),
        implementation=sha256_file(__file__),
        source=sha256_file(anchor),
        panels=out,
    )
    path = p.OUT / "conjunction" / (reader + kind + ".json")
    if not check and not path.exists():
        save_json(path, doc)
    assert load_json(path) == doc


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=p.READERS)
    a.add_argument("--screen", action="store_true")
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
