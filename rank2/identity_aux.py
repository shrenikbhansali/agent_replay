"""Common 20-generator LLMRouterBench controls. Two separate CPU invocations.

Run 'lock', publish rank2_identity_aux.json under prereg/, then run 'assess'.
Neither stage changes a primary choice. Both require the three primary locks
and the verified primary action record, plus the technical rbench_aux.json.
'--self-test' imports no archive readers.
"""
import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import numpy as np

from rank2.mt_inference import Resampling, interval

CONTROLS = "87ed02e358ca10e305723cc42180a22c14a74e71a10a22e7520eccf4f1c95b32"
LOCK_NAME = "rank2_identity_aux.json"
# These are limitations of the documented evaluators, not claims about any row.
# See rank2/rbench_methods.md for revision-specific sources and line numbers.
CAVEATS = {
    "livecodebench": ("matched_primary", "Extracted code. Missing delimiters, runner failures and private-test decoding can affect acceptance."),
    "mmlupro": ("matched_primary", "Archived test_1000 subset. Letter extraction and case-sensitive equality need not reflect the displayed answer."),
    "bbh": ("reasoning", "Solved demonstrations and math normalization on heterogeneous answers. Units or logical distinctions can be lost."),
    "korbench": ("parser_stress", "Shared rules and solved demonstrations. Some math paths can extract brackets twice, rejecting valid strings."),
    "finqa": ("noisy_grade", "A fallback rounds a decimal substring to zero places. Equal rounded values can hide numerical errors."),
    "medqa": ("choice_format", "A-D extraction and literal key match share parser risks with MMLU-Pro."),
    "kandk": ("conclusion_format", "Substring and conclusion-index rules can reject paraphrases or miss contradictions."),
    "humaneval": ("exposed_tests", "Generation prompt includes test function. The judge sees the same prompt subject to truncation."),
    "mbpp": ("exposed_tests", "Prompt and grading use the same assertions. The archive split may differ from the original test split."),
}


def restrict(table, systems):
    """Keep every row and the exact split, even when the large roster lost rows."""
    assert systems == sorted(set(systems)) and set(systems) <= set(table.systems)
    j = [table.systems.index(name) for name in systems]
    return replace(table, systems=systems, scores=table.scores[:, j, :],
                   y=None if table.y is None else table.y[:, j])


class Extended(Resampling):
    """Reproduce primary draws first, then continue the stream for new IDs.

    Keep only columns needed here. All common and full menus share a draw
    for a repeated origin, including repeats spanning tasks. Chunking limits RAM.
    """
    def __init__(self, primary, tables, draws, seed, block=128):
        assert np.array_equal(primary, np.unique(primary))
        self.groups = np.unique(np.concatenate([d.groups for d in tables]))
        _, keep, dest = np.intersect1d(primary, self.groups, return_indices=True)
        new = np.flatnonzero(~np.isin(self.groups, primary))
        self.counts = dict(primary_total=len(primary), reused=len(keep), new=len(new))
        rng = np.random.default_rng(seed)
        self.exp = np.empty((draws, len(self.groups)))
        for count, src, dst in ((len(primary), keep, dest), (len(new), slice(None), new)):
            for offset in range(0, draws, block):
                n = min(block, draws-offset)
                self.exp[offset:offset+n, dst] = rng.exponential(size=(n, count))[:, src]


def columns(part, policies, contrasts):
    """First value is the point estimate. Other rows are paired replicates."""
    scores = np.vstack((part["policy"], part["policy_boot"]))
    effects = np.vstack((part["effects"], part["boot"]))
    x = {k: scores[:, i] for i, k in enumerate(policies)}
    x.update({k: effects[:, i] for i, k in enumerate(contrasts)})
    x["shuffle"] = x["Pair"] - x["target"]
    x["H-F"] = x["History"] - x["Full"]
    assert np.allclose(x["History"]-x["shuffle"], x["mix_cost"], atol=1.e-9, rtol=0)
    return x


def summarize(cases):
    """Equal task mean, paired over the same draws. Never pool the seven auxiliaries."""
    assert cases and all(set(d) == set(cases[0]) for d in cases)
    out = {}
    for k in cases[0]:
        m = np.mean([d[k] for d in cases], axis=0)
        out[k] = dict(estimate=float(m[0]), ci=interval(m[1:]))
    return out


def difference(smaller, original):
    assert set(smaller) == set(original)
    return {k: smaller[k]-original[k] for k in smaller}


def metadata():
    from rank2.identity_verify import TARGET, proof, DRAWS, SEED
    proof()
    from rank2.identity_data import DIR, ROOT, sha, LOCK, PLAN_SHA
    from rank2.identity_rbench import TAGS
    assert sha(ROOT/"prereg/rank2_identity_controls.md") == CONTROLS
    files = ["rbench_aux", "rbench_primary", "rbench_enroll", "rbench_bank"]
    files += ["rbench_enc_"+tag for tag in TAGS]
    return dict(source="rbench_aux", plan=PLAN_SHA, controls=CONTROLS, proof=sha(TARGET),
                primary=sha(LOCK["rbench"]), code=sha(Path(__file__)), draws=DRAWS, seed=SEED,
                inputs={k: sha(DIR/(k+".json")) for k in files})


def read_tables(primary, sealed=None):
    """Opening outcomes requires an authenticated replay of all nine decisions."""
    meta = metadata()
    from rank2.identity_data import DIR, ROOT, sha, LOCK
    assess = sealed is not None
    assert primary == json.loads(LOCK["rbench"].read_text())["panels"]
    if assess:
        path = ROOT/"prereg"/LOCK_NAME
        digest = sha(path)
        lock = json.loads(path.read_text())
        assert lock["sealed"] is True and lock["meta"] == meta and lock["panels"] == sealed
        assert all(z["future"]["labels"] is None for z in sealed.values())
        compare(sealed, replay(primary))
        assert meta == metadata() and digest == sha(path)
    from rank2.identity_rbench import TASKS, TAGS, data, enrollment
    from rank2.rbench_bank import SUITES, cohort
    bank, screen = enrollment()
    assert SUITES[:2] == TASKS and set(SUITES) == set(CAVEATS)
    systems = cohort()
    assert len(systems) == 20
    tables = {}
    for name, tasks in (("primary", TASKS), ("aux", SUITES[2:])):
        spec = json.loads((DIR/("rbench_"+name+".json")).read_text())
        assert spec["tasks"] == tasks and set(spec["evidence"]) == set(tasks)
        assert spec["enrollment"] == sha(DIR/"rbench_enroll.json")
        if name == "aux":
            assert spec["code"] == sha(ROOT/"rank2/identity_rbench.py")
        for task in tasks:
            a, b = data(task, bank, spec["evidence"], assess)
            assert a.judges == TAGS and (b.y is not None) == assess
            assert bank["suites"][task]["common"] == systems
            for side, d in zip(("select", "assess"), (a, b)):
                ref = screen["panels"][task][side]
                assert len(d.ids) == ref["n"] and len(set(d.groups)) == ref["groups"]
            if task in TASKS:
                z = primary[a.name]
                assert a.systems == z["systems"] and a.desc() == z["history"]
                assert dict(b.desc(), labels=None) == z["future"]
            else:
                assert a.systems == systems
            tables[task] = (a, b)
    history = set().union(*(set(a.groups) for a, _ in tables.values()))
    future = set().union(*(set(b.groups) for _, b in tables.values()))
    assert not history & future and len(history | future) == screen["groups"]
    return tables, systems, screen


def replay(primary):
    """Historical outcomes and future scores only, before any auxiliary labels."""
    from rank2.identity_fit import decision
    tables, systems, _ = read_tables(primary)
    sealed = {}
    for a, b in tables.values():
        assert b.y is None
        sealed[a.name] = decision(restrict(a, systems), restrict(b, systems))
        assert sealed[a.name]["future"]["labels"] is None
        print("checked", a.name, flush=True)
    return sealed


def compare(lock, actual):
    """Allow only tiny differences in numeric fits. Hashes, orders and IDs are exact."""
    if isinstance(actual, dict):
        assert isinstance(lock, dict) and set(lock) == set(actual)
        for k in actual:
            compare(lock[k], actual[k])
    elif isinstance(actual, list):
        assert isinstance(lock, list) and len(lock) == len(actual)
        for v, w in zip(lock, actual):
            compare(v, w)
    elif isinstance(actual, float):
        assert abs(lock-actual) < 1.e-9
    else:
        assert lock == actual


def evaluate(primary, sealed):
    from rank2.identity_data import ROOT, sha
    from rank2.identity_rbench import TASKS
    from rank2.identity_verify import proof, DRAWS, SEED
    from rank2.identity_assess import panel, POLICY, CONTRASTS, field
    from rank2.identity_controls import refit, subset, R
    from rank2.identity_fit import order_digest

    verified = proof()
    tables, systems, screen = read_tables(primary, sealed)
    raw_groups = ROOT/".bench/rank2"/verified["job"]/"components.json"
    assert sha(raw_groups) == verified["groups"]
    groups = np.array(json.loads(raw_groups.read_text())[1])
    registered = {u for u in groups if u.startswith("rbench:")}
    assert registered == set().union(*(set(tables[s][1].groups) for s in TASKS))
    base = Extended(groups, [b for _, b in tables.values()], DRAWS, SEED)
    reports, common, full, change = {}, {}, {}, {}
    for task, (a, b) in tables.items():
        c, d = restrict(a, systems), restrict(b, systems)
        z = sealed[c.name]
        part = panel(c, d, z, base)
        common[task] = columns(part, POLICY, CONTRASTS)
        role, issue = CAVEATS[task]
        enrollment = screen["panels"][task]
        integrity = {s: enrollment[s]["different_truth"] for s in ("select", "assess")}
        reports[task] = dict(role=role, caveat=issue, common20=summarize([common[task]]),
                             screened_systems=len(a.systems), different_truth_rows_on_screen=integrity,
                             history_vs_best=field([part["raw"]], [1.]), diagnostic=part["report"])
        if task in TASKS:
            # Cross-check the Common20 comparator already in identity_controls.
            cols = [a.systems.index(s) for s in systems]
            judges = list(range(len(a.judges)))
            scores, choice = refit(subset(a, cols, judges), replace(subset(b, cols, judges), y=None))
            assert choice == dict(H=systems[z["system"]], P=c.judges[z["choices"]["Pair"]],
                                  F=c.judges[z["choices"]["Full"]])
            assert all(order_digest(scores[:, :, i]) == z["orders"][k] for i, k in enumerate(R))
            original = panel(a, b, primary[a.name], base)
            full[task] = columns(original, POLICY, CONTRASTS)
            change[task] = difference(common[task], full[task])
            reports[task].update(original=summarize([full[task]]),
                                 common20_minus_original=summarize([change[task]]))
        print("evaluated", task, flush=True)
    matched = dict(tasks=TASKS, common20=summarize([common[t] for t in TASKS]),
                   original=summarize(list(full.values())),
                   common20_minus_original=summarize(list(change.values())))
    modules = ("identity_assess", "identity_controls", "mt_inference", "route_inference")
    return dict(panels=reports, matched=matched, groups=base.counts,
                scripts={k: sha(ROOT/"rank2"/(k+".py")) for k in modules},
                resampling="Primary Exp(1) draws followed by the sorted additional assessment groups.",
                units="Recorded binary acceptance in percentage points. Conditional paired percentile intervals.",
                scope="Secondary controls only. The two matched tasks reuse primary prompts and answers. "
                      "Historical choices are refit independently on each 20-system panel. "
                      "No auxiliary pooling or independent confirmation. See rank2/rbench_methods.md.")


def run(stage):
    if not __debug__ or stage not in ("lock", "assess"):
        raise RuntimeError("Use assertions and choose lock or assess")
    meta = metadata()
    from rank2.identity_data import ROOT, LOCK, sha
    from rank2.decision import save
    job = os.environ["SLURM_JOB_ID"]
    root = Path(os.environ["RANK_PRIVATE"])
    primary = json.loads(LOCK["rbench"].read_text())["panels"]
    if stage == "lock":
        records = replay(primary)
        assert meta == metadata()
        save(root/LOCK_NAME, dict(job=job, meta=meta, sealed=True, panels=records))
    else:
        path = ROOT/"prereg"/LOCK_NAME
        digest = sha(path)
        result = evaluate(primary, json.loads(path.read_text())["panels"])
        assert meta == metadata() and digest == sha(path)
        save(root/"identity_aux.json", dict(job=job, meta=meta, lock=digest, **result))
    print("PASS", stage, len(CAVEATS))


def self_test():
    from rank2.mt_eval import group_weights
    @dataclass
    class Toy:
        systems: list
        groups: np.ndarray
        scores: np.ndarray
        y: object

    a = Toy(["a", "b", "c"], np.array(["a", "z", "z", "m"]),
            np.arange(24.).reshape(4, 3, 2), np.arange(12.).reshape(4, 3))
    b = restrict(a, ["a", "c"])
    assert b.groups is a.groups and np.array_equal(b.scores, a.scores[:, ::2])
    assert np.array_equal(b.y, a.y[:, ::2]) and restrict(replace(a, y=None), b.systems).y is None
    c = replace(a, groups=np.array(["a", "k", "m", "k"]))
    old = np.array(["a", "q", "s", "z"])
    draws = 35
    seed = 731
    base = Extended(old, [a, c], draws, seed, block=7)
    rng = np.random.default_rng(seed)
    x = rng.exponential(size=(draws, len(old)))
    y = rng.exponential(size=(draws, 2))
    assert list(base.groups) == ["a", "k", "m", "z"]
    assert np.array_equal(base.exp, np.column_stack((x[:, 0], y, x[:, 3])))
    v = base.view(a, group_weights(a.groups))
    q = v.reduce(a.y[:, 0])
    expected = np.column_stack((x[:, 0], y[:, 1], x[:, 3]))
    np.testing.assert_allclose(q.draw, expected @ [0., 9., 4.5] / expected.sum(1))
    assert np.array_equal(Extended(old, [a, c], draws, seed).exp, base.exp)
    policies = ["History", "Pair", "Full"]
    contrasts = ["target", "mix_cost"]
    u = dict(policy=[5., 4., 2.], policy_boot=[[6., 5., 1.], [3., 4., 4.]],
             effects=[2., 3.], boot=[[2., 3.], [1., 0.]])
    z = columns(u, policies, contrasts)
    assert list(z["shuffle"]) == [2., 3., 3.] and list(z["H-F"]) == [3., 5., -1.]
    assert summarize([difference(z, z)])["shuffle"]["ci"] == [0., 0.]
    compare({"labels": None, "P": [0., 1]}, {"labels": None, "P": [1.e-12, 1]})
    try:
        compare({"labels": "tampered"}, {"labels": None})
    except AssertionError:
        pass
    else:
        raise AssertionError("A changed label commitment must be rejected")
    print("PASS synthetic alignment, replay gate, draw continuation and paired comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("lock", "assess"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test == bool(args.stage):
        parser.error("Select exactly one of lock, assess or --self-test")
    if args.self_test:
        self_test()
    else:
        run(args.stage)
