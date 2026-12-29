"""Reconstruct anonymous grade tensors, after checking the original evidence locally."""

# ruff: noqa: E402
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import secrets
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "runs/v4"
DOC = ROOT / "results/v4"
PAPER = ROOT / "paper/calculation"
TEMP = PAPER / "build/artifact"
sys.path.insert(0, str(ROOT / "src"))
from v4.order_inputs import digest
from v4.once_check import OUTCOMES
from v4.once import MODES
from v4.prose_check import LABELS

WRITERS = ("o37", "qwen3")
TASKS = ("gsm", "svamp", "tab")
SINGLE = ("svamp", "asdiv", "singleop")
A = ("forkF", "forkL", "nextF", "nextL", "sym")
TR = ("p100", "p0", "p50", "balance100", "balance0", "p80", "p20", "p65", "p35")
WIDTH = dict(gsm=1319, svamp=1000, tab=5710)
HEADS = {}
ORDERS = {}
HASHES = {}
CASE_DIGESTS = {}
PARSER_FLAGS = {}


def sha(b):
    return sha256(b).hexdigest()


def verify(file):
    h = sha(file.read_bytes())
    HASHES[str(file.relative_to(ROOT))] = h
    return h


def read(study, tag):
    directory = RAW / study
    if study in (
        "path_values",
        "single_trace",
        "prose",
        "paired_instructions",
        "grouping",
        "explanations",
        "draft_box",
        "active_instruction",
        "line_stop",
        "numerical_headings",
        "inheritance",
        "inherit_digit",
        "checked_transfer",
    ):
        directory /= "fits"
    folder = directory / tag
    ref = DOC / study / "checks" / (tag + ".json")
    verify(ref)
    r = json.loads(ref.read_text())
    assert sha((folder / "complete.json").read_bytes()) in r.values(), tag
    results = folder / "scores.npz"
    assert sha(results.read_bytes()) in r.values()
    with np.load(results, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    assert digest(z) == r["digest"]
    assert all(x.dtype.kind in "fiub" and np.isfinite(x).all() for x in z.values())
    return z, r


def load(study, m, arms, start, n):
    data = []
    early = defaultdict(set)
    late = defaultdict(set)
    for a in arms:
        row = []
        for seed in range(start, start + (1 if a == "base" else n)):
            x, r = read(study, f"{m}_{a}_{seed}")
            assert (
                (r["reader"], r["arm"], r["seed"]) == (m, a, seed)
                if "arm" in r
                else r["task"] in (a, f"{m}_{a}_{seed}")
            )
            if study in ("one_operation", "paired_instructions"):
                for t in SINGLE:
                    key = r["tasks"][t]["cases"]
                    assert key == CASE_DIGESTS.setdefault(t, key), (
                        study,
                        m,
                        a,
                        seed,
                        t,
                    )
            if a != "base":
                early[seed].add(r["early"])
                late[seed].add(r["late"])
            row.append(x)
        data.append(row * n if a == "base" else row)
    assert all(len(v) == 1 for v in early.values())
    assert all(len(v) == len(arms) - int("base" in arms) for v in late.values())
    return {k: np.array([[x[k] for x in row] for row in data]) for k in data[0][0]}


def fixed(x):
    assert np.all(x == x[0, 0])
    return x[0, 0]


def bits(x):
    assert ((x == 0) | (x == 1)).all()
    return x.astype("u1")


def order(name, n):
    # Keep the assignment to source IDs and all original response logs private.
    folder = RAW / "calculation_release"
    folder.mkdir(exist_ok=True, mode=0o700)
    k = folder / "order.bin"
    if not k.exists():
        with k.open("xb") as out:
            k.chmod(0o600)
            out.write(secrets.token_bytes(32))
    data = k.read_bytes()
    assert len(data) == 32 and k.stat().st_mode & 0o077 == 0
    cohort = name.split("-", 1)[-1]
    if name.split("-", 1)[0] in ("one", "ordinary", "paired"):
        # The same blinded questions in both models. Require exact ordered-ID
        # equality on every panel before this shared permutation can be used.
        task = name.rsplit("-", 1)[1]
        assert task in CASE_DIGESTS
        cohort = "single-operation-" + task
    seed = int(sha(data + (cohort + "-" + str(n)).encode())[:16], 16)
    base = cohort, n
    return ORDERS.setdefault(base, np.random.default_rng(seed).permutation(n))


def dump(name, arms, arrays, features):
    assert name not in HEADS and arrays.keys() == features.keys()
    entry = dict(arms=list(arms), arrays={})
    npz = {}
    for key, x in arrays.items():
        # The question order is shared across fits, conditions and masks.
        # Derive the permutation independently for every cohort.
        fields, *rest = features[key]
        scale = rest[0] if rest else 1
        assert x.ndim >= 2 and x.shape[-1] == len(fields)
        axis = 0 if x.ndim == 2 else 2
        n = x.shape[axis]
        if axis == 2:
            assert x.shape[0] == len(arms)
        cfg = entry["arrays"][key] = dict(
            fields=fields, scale=scale, shape=list(x.shape)
        )
        if scale != -1:
            x = np.take(x, order(name, n), axis=axis)
        else:
            assert key in ("steps", "status")
        if scale == 1:
            out = bits(x)
        elif scale in (8, 65535):
            assert x.min() >= 0 and x.max() <= 1 + 1e-7
            out = np.rint(x * scale).astype("u1" if scale == 8 else "<u2")
            assert np.max(np.abs(x - out.astype(float) / scale)) <= 0.5001 / scale
        elif scale == -1:
            assert np.isfinite(x).all()
            out = x.astype("<f8")
        elif scale == 0:
            assert np.isfinite(x).all() and np.max(abs(x)) < 10000
            out = np.round(x, 3).astype("<f4")
        else:
            raise ValueError
        npz[key] = out
        cfg["hash"] = sha(out.tobytes())
    HEADS[name] = entry
    np.savez_compressed(TEMP / (name + ".npz"), **npz)


def one(study, label, m, arms, seed, n):
    data = load(study, m, arms, seed, n)
    fields = list(OUTCOMES)
    if study == "paired_instructions":
        fields += ["relative", "log_odds"]
    for t in SINGLE:
        x = data[t]
        assert x.shape[:2] == (len(arms), n) and x.shape[3:] == (
            len(MODES),
            2,
            len(fields),
        )
        assert np.all(x[..., :6].sum(-1) == 1)
        base = ("initial", "unique", "words")
        flags = np.stack([fixed(data[t + "_" + a]) for a in base], -1)
        assert np.all((x[..., fields.index("shared")] == 0) == flags[:, 0, None, None])
        groups = dict(masks=flags, grade=x[..., :9])
        fs = dict(masks=(base,), grade=(fields[:9],))
        k = ["mass", "bad_mass", "one_token", "bad_one_token"]
        if "relative" in fields:
            k.append("relative")
        groups["prob"] = x[..., [fields.index(y) for y in k]]
        fs["prob"] = (k, 65535)
        if "log_odds" in fields:
            groups["odds"] = x[..., -1:]
            fs["odds"] = (["log_odds"], 0)
        dump("-".join([label, m, t]), arms, groups, fs)


def by_task(data, name):
    prefix = name + "__"
    return {k.removeprefix(prefix): x for k, x in data.items() if k.startswith(prefix)}


def flags(x, names):
    return np.stack([fixed(x[k]) for k in names], -1)


def both(x, names, format_key=lambda k, j: k + str(j)):
    return np.stack(
        [np.stack([x[format_key(k, j)] for k in names], -1) for j in (0, 1)], -2
    )


def valid_expressions(t, masks):
    evidence = DOC / "single_trace/correction/numerals.json"
    path = RAW / "single_trace/correction/numerals.npz"
    verify(evidence)
    record = json.loads(evidence.read_text())
    assert record["measured"] == sha(path.read_bytes())
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    assert digest(arrays) == record["digest"]
    fields = record["flags"]
    values = arrays[t]
    assert dict(zip(fields, values.sum(0).tolist())) == record["analysis"][t]["counts"]
    assert np.array_equal(values[:, 2:4], masks[:, :2])
    return values, fields


def include_correction(arrays, fs, t, m, n, arms):
    phase = "all" if n == 3 else "extra"
    name = f"{m}_{phase}.json"
    base = DOC / "single_trace/correction"
    path = base / "release" / name
    if not path.is_file() and n == 1:
        assert m in WRITERS
        return
    verify(path)
    link = json.loads(path.read_bytes())
    assert link["program"] == verify(ROOT / "src/v4/trace_grades.py")
    assert link["numeric"] == verify(base / "numerals.json")
    assert link["source"] == verify(base / name)
    bank = RAW / "single_trace/correction" / name.replace(".json", ".npz")
    assert sha(bank.read_bytes()) == link["archive"]
    with np.load(bank, allow_pickle=False) as g:
        data = dict(g)
    assert digest(data) == link["digest"]
    ids = link["arms"]
    values = data[t]
    assert values.shape == (len(ids), n, WIDTH[t], 2, 3)
    # Primary development archives can use a subset of their checked policies.
    assert n == 1 or set(ids) == set(arms) | {"base"}
    x = np.zeros((*arrays["whole"].shape[:-1], 2), dtype=np.uint8)
    for j, arm in enumerate(arms):
        if arm not in ids:
            assert n == 1 and arm.startswith("balance")
            continue
        idx = ids.index(arm)
        assert np.array_equal(arrays["whole"][j, ..., 0], values[idx, ..., 0])
        x[j] = values[idx, ..., 1:]
    if "base" in ids:
        base = values[ids.index("base")]
        assert np.array_equal(base, np.broadcast_to(base[0], base.shape))
        arrays["stocktrace"] = base[0].reshape(len(base[0]), -1)
        fs["stocktrace"] = (
            ["right0", "first0", "second0", "right1", "first1", "second1"],
        )
    arrays["either"] = x
    fs["either"] = (["first", "second"],)
    arrays["eligibility"] = data[t + "_pop"]
    fs["eligibility"] = (link["flags"],)


def math_data(m, n, block, arms):
    ordinary = block == "trace"
    a = load(
        "single_trace" if ordinary else "path_values",
        m,
        arms,
        176001 if ordinary else 174001,
        n,
    )
    for t in TASKS:
        for source in ["o37"] if ordinary else ["o37", "ms24"]:
            x = by_task(a, t if ordinary else source + "_" + t)
            names = ["solver_a", "solver_b"] if ordinary else ["s0", "s1"]
            names += ["conflict", "hidden"]
            full = (
                ["full", "loose", "format", "ended"]
                if ordinary
                else ["full", "relaxed", "format", "complete"]
            )
            masks = flags(x, names)
            ok = masks[:, 3].astype(bool)
            assert len(masks) == WIDTH[t] and (masks[ok, 0] + masks[ok, 1] == 1).all()
            arrays = dict(masks=masks, whole=both(x, full))
            fs = dict(masks=(names,), whole=(full,))
            if source == "o37":
                arrays["validity"], labels = valid_expressions(t, masks)
                fs["validity"] = (labels,)
            if ordinary:
                include_correction(arrays, fs, t, m, n, arms)
                fields = [
                    "value",
                    "wrong",
                    "true_steps",
                    "false_steps",
                    "other",
                    "relaxed",
                ]
                arrays["choice"] = both(x, fields, lambda k, j: f"{k}_{j}")
                fs["choice"] = (fields,)
            else:
                parts = [
                    "both_one",
                    "both_multi",
                    "mixed",
                    "no_substring",
                    "no_reuse",
                    "simple",
                ]
                arrays["filters"] = flags(x, parts)
                fs["filters"] = (parts,)
                single = ["exec_valid", "exec_invalid", "exact_valid", "exact_invalid"]
                arrays["tests"] = np.stack(
                    [x[f] for f in single] + [x["solo"][:, :, ok]], -1
                )
                fs["tests"] = (single + ["solo"],)
                arrays["solo"] = x["solo"][..., None]
                fs["solo"] = (["solo"],)
                for a1, tag in (("choose", "choice"), ("only", "direct")):
                    fields = [
                        "final",
                        "wrong",
                        "right_path",
                        "wrong_path",
                        "format",
                        "complete",
                        "relaxed",
                    ]
                    arrays[tag] = both(
                        x,
                        fields,
                        lambda k, j: a1 + "_" + ("front", "back")[j] + "_" + k,
                    )
                    fs[tag] = (fields,)
            assert np.array_equal(
                arrays["choice"][..., 0, 0],
                np.where(masks[ok, 0], x["full0"][:, :, ok], x["full1"][:, :, ok]),
            )
            label = block if source == "o37" else "transfer"
            name = "-".join([label, m, t])
            fullperm = order(name, len(ok))
            subperm = np.cumsum(ok)[fullperm[ok[fullperm]]] - 1
            assert np.array_equal(
                ORDERS.setdefault((m + "-" + t, len(subperm)), subperm), subperm
            )
            dump(name, arms, arrays, fs)


def replay(m, n):
    a = load("calculation", m, A[:2], 174001, n)
    for task in TASKS:
        x = by_task(a, task)
        cols = ["fixed", "changed"]
        keep = flags(x, cols)
        fields = [
            "draw_value",
            "draw_error",
            "draw_right",
            "draw_wrong",
            "draw_ended",
            "draw_format",
        ]
        extra = [
            "greedy_value",
            "greedy_error",
            "greedy_right",
            "greedy_wrong",
            "valid_value",
            "valid_error",
            "invalid_value",
            "invalid_error",
            "switch",
            "switch_trace",
            "contra",
            "edited_value",
            "edited_error",
            "joint_value",
            "joint_error",
            "tracks",
            "retains",
            "all_values",
            "all_traces",
            "reverse",
        ]
        dump(
            "-".join(["replay", m, task]),
            A[:2],
            dict(masks=keep, draw=both(x, fields), grade=both(x, extra)),
            dict(masks=(cols,), draw=(fields, 8), grade=(extra,)),
        )


def stock(m, quick):
    for t in TASKS:
        parts = [t] if t != "tab" else [f"tab{k}" for k in range(6)]
        if quick and any(
            not (DOC / "prose/checks" / f"{m}_{part}_0.json").is_file()
            for part in parts
        ):
            continue
        r = [read("prose", f"{m}_{part}_0")[0] for part in parts]

        def zigzag(field):
            arrays = [z[field] for z in r]
            return np.stack(
                [arrays[i % len(parts)][i // len(parts)] for i in range(WIDTH[t])]
            )

        x = zigzag(t)
        masks = zigzag(t + "_f")
        fs = ["s0", "s1", "conflict", "hidden"]
        with np.load(TEMP / f"path-{m}-{t}.npz", allow_pickle=False) as earlier:
            assert np.array_equal(
                masks[order("stock-" + m + "-" + t, len(x))], earlier["masks"]
            )
        dump(
            "stock-" + m + "-" + t,
            ["original"],
            dict(masks=masks, score=x[None, None, ..., :9]),
            dict(masks=(fs,), score=(LABELS[:9],)),
        )


def spoken(m, quick):
    # Numerical writers asked for a boxed explanation. Both first-fit
    # format screens failed the stopping rule. Keep the failures.
    samples = []
    for arm in A[:2]:
        x, r = read("prose", f"{m}_{arm}_174001")
        assert r["reader"] == m and r["seed"] == 174001 and r["part"] == arm
        samples.append(x)
    for t in TASKS:
        masks = samples[0][t + "_f"]
        assert np.array_equal(masks, samples[1][t + "_f"]) and masks[:, 3].all()
        dump(
            "free-" + m + "-" + t,
            A[:2],
            dict(
                masks=masks, score=np.stack([s[t] for s in samples])[:, None, ..., :13]
            ),
            dict(masks=(["s0", "s1", "conflict", "hidden"],), score=(LABELS[:13],)),
        )
    # Full explanation histories. Reference receives the identical item.
    refs = {}
    anchors = {}
    panels = json.loads(
        (DOC / "explanations/checks" / (m + "_sym_180001.json")).read_text()
    )["panels"]
    for t in TASKS:
        anchors[t] = {panels[t]["ids"]}
    if not quick:
        from v4.explain_report import reference

        refs, checks = reference(m, anchors)
        assert len(checks) == 8
    for kind, study, stem in (
        ("whole", "explanations", "whole"),
        ("word", "explanations", "fork"),
        ("draft", "draft_box", "fork"),
    ):
        if kind == "draft":
            if quick and not all(
                (DOC / study / "checks" / f"{m}_{a}_180001.json").exists()
                for a in ("forkF", "forkL", "sym")
            ):
                continue
            triple = not quick and any(
                json.loads((DOC / study / f"{model}_pilot.json").read_text())["advance"]
                for model in WRITERS
            )
        else:
            triple = (
                not quick
                and json.loads((DOC / study / f"{m}_{stem}_pilot.json").read_text())[
                    "decision"
                ]["advance"]
            )
        n = 3 if triple else 1
        arms = (stem + "F", stem + "L", "sym")
        for arm in arms:
            for j in range(n):
                x = json.loads(
                    (DOC / study / "checks" / f"{m}_{arm}_{180001+j}.json").read_text()
                )["panels"]
                assert all({x[t]["ids"]} == anchors[t] for t in TASKS)
        records = load(study, m, arms, 180001, n)
        for t in TASKS:
            data = records[t]
            mask = fixed(records[t + "_f"])
            assert mask[:, 4].sum() == (1000 if t == "tab" else WIDTH[t])
            assert mask[:, 3].sum() == dict(gsm=247, svamp=181, tab=496)[t]
            assert mask[:, 3:].any(1).all()
            fields = list(LABELS[:13])
            keep = list(range(13))
            if kind == "draft":
                from v4.draft_check import EXTRA

                fields.extend(EXTRA)
                keep.extend(range(len(LABELS), len(LABELS) + len(EXTRA)))
            groups = dict(masks=mask, score=data[..., keep])
            fs = dict(
                masks=(["s0", "s1", "conflict", "hidden", "use"],), score=(fields,)
            )
            if t in refs:
                # Mask-like 2D representation of a common reference (no fit index).
                groups["stock"] = refs[t][..., 0]
                fs["stock"] = (["solo", "order0", "order1"],)
            dump("-".join([kind, m, t]), arms, groups, fs)


def alternative(m, quick):
    # Same complete list of prompt tokens within an instruction swap.
    if quick and not all(
        (DOC / "active_instruction/checks" / f"{m}_{a}_174001.json").exists()
        for a in A[:2]
    ):
        return
    data = load("active_instruction", m, A[:2], 174001, 1 if quick else 3)
    for t in (*SINGLE, "add", "longgsm", "longtab", "longsvamp"):
        x = data[t]
        assert x.shape[3:7] == (2, 2, 2, 2)
        if t.startswith("long"):
            groups = dict(grade=x)
            fs = dict(grade=(["single", "many", "invalid"],))
        else:
            fields = ["mass", "bad_mass", "one_token", "bad_one_token"]
            groups = dict(
                masks=fixed(data[t + "_f"]),
                grade=x[..., :9],
                prob=x[..., [OUTCOMES.index(k) for k in fields]],
            )
            fs = dict(
                masks=(["initial", "unique"],),
                grade=(OUTCOMES[:9],),
                prob=(fields, 65535),
            )
        dump("-".join(["rules", m, t]), A[:2], groups, fs)


def controlled(m, n):
    arms = ("JF", "JL", "KF", "KL")
    clocks = ["unit", "raw", "full", "actual", "scale"]
    fields = [
        "active",
        "dropped",
        "treated",
        "first_loss",
        "later_loss",
        "grad_path",
        "grad_shift",
        "adam_shift",
        "overall",
    ]
    for mode in ("python", "sql", "math"):
        for kind, label in (("raw", "grad"), ("full", "adam")):
            name = f"{mode}_{m}_{kind}_{n}"
            ref = DOC / "step_control/release" / (name + ".json")
            if n == 1 and not ref.is_file():
                continue
            verify(ref)
            b = json.loads(ref.read_bytes())
            assert b["program"] == verify(ROOT / "src/v4/step_evidence.py")
            cat = DOC / "step_control" / (name + ".json")
            assert b["source"] == verify(cat)
            r = json.loads(cat.read_bytes())
            assert (r["kind"], r["reader"], r["mode"], len(r["exposure"])) == (
                kind,
                m,
                mode,
                n,
            )
            outcomes = RAW / "step_control/release" / (name + ".npz")
            assert sha(outcomes.read_bytes()) == b["archive"]
            with np.load(outcomes, allow_pickle=False) as file:
                a = dict(file)
            assert digest(a) == b["digest"]
            times = a.pop("steps").transpose(2, 0, 1, 3)
            assert times.shape[:2] == (4, n)

            def diag(fit, arm):
                v = fit["measures"][arm]
                return [
                    fit["active"],
                    fit["dropped"],
                    fit["contexts"],
                    *v["endpoint"],
                    v["gradient_length"],
                    v["gradient_distance"],
                    v["adam_distance"],
                    v["total_distance"],
                ]

            details = np.array([[diag(y, z) for y in r["exposure"]] for z in arms])[
                :, :, None, :
            ]
            for t in r["tests"]:
                mask = a.pop(t)
                v = dict(grade=mask, steps=times, status=details)
                config = dict(
                    grade=(["right", "wrong" if mode == "math" else "solo"],),
                    steps=(clocks, -1),
                    status=(fields, -1),
                )
                if t + "_db" in a:
                    db = a.pop(t + "_db")
                    assert (
                        db.shape[0] == mask.shape[2]
                        and db.sum(1).min() == db.sum(1).max() == 1
                    )
                    # Shuffle the columns as well, keeping the partition only.
                    v["groups"] = db[:, order("db-" + m + "-" + t, db.shape[1])]
                    config["groups"] = ([str(i) for i in range(db.shape[1])],)
                dump("-".join([label, m, t]), arms, v, config)
            assert not a


def verified_teachers(m, n):
    from v4.inherit_archive import COLUMNS, MARKERS
    from v4.inherit_inputs import PRE, SEEDS

    grades = []
    ids = set()
    markers = []
    for s in SEEDS[:n]:
        file = DOC / "inheritance" / "grades" / f"{m}_{s}.json"
        verify(file)
        evidence = json.loads(file.read_text())
        assert verify(DOC / "inheritance" / "pairs" / file.name) == evidence["source"]
        assert evidence["fields"] == list(COLUMNS) and evidence["flags"] == list(
            MARKERS
        )
        assert (
            evidence["reader"] == m and evidence["seed"] == s and evidence["n"] == 973
        )
        z = RAW / "inheritance" / "grades" / f"{m}_{s}.npz"
        assert sha(z.read_bytes()) == evidence["measurement"]
        with np.load(z, allow_pickle=False) as raw:
            assert digest(dict(raw)) == evidence["data"]
            x = bits(raw["outcomes"])
            assert x.shape == (2, 973, 2, len(COLUMNS))
            assert x.sum(1).tolist() == evidence["totals"]
            grades.append(x)
            markers.append(raw["masks"])
        ids.add(evidence["order"])
    assert len(ids) == 1 and all(np.array_equal(q, markers[0]) for q in markers)
    dump(
        f"teach-{m}-gsm",
        PRE,
        dict(grade=np.stack(grades, 1), masks=markers[0]),
        dict(grade=(list(COLUMNS),), masks=(list(MARKERS),)),
    )


def students(m, pilot):
    from v4.inherit_inputs import ARMS, SEEDS
    from v4.inherit_archive import FIELDS
    from v4.draft_check import NAMES

    parent = DOC / "inheritance"
    if pilot and not (parent / "grades" / f"{m}_{SEEDS[0]}.json").is_file():
        return
    expanded = (not pilot or (parent / f"{m}_all.json").is_file()) and any(
        json.loads((parent / f"{who}_screen.json").read_text())["advance"]
        for who in WRITERS
    )
    stage = "all" if expanded else "screen"
    if pilot and not expanded and (parent / f"{m}_reverse.json").exists():
        stage = "reverse"
    arms = ARMS if stage in ("all", "reverse") else ARMS[:2]
    seeds = SEEDS if expanded else SEEDS[:1]
    verified_teachers(m, len(seeds))
    record = parent / f"{m}_{stage}.json"
    if pilot and not record.exists():
        return
    verify(record)
    report = json.loads(record.read_text())
    assert report["seeds"] == list(seeds) and report["stage"] == stage
    data = defaultdict(list)
    flags = {}
    ids = {}
    start = defaultdict(set)
    cells = [NAMES.index(k) for k in FIELDS]
    for hist in arms:
        for s in seeds:
            tag = f"{m}_{hist}_{s}"
            scores, r = read("inheritance", tag)
            assert (
                verify(parent / "checks" / (tag + ".json")) == report["reference"][tag]
            )
            assert (r["reader"], r["arm"], r["seed"]) == (m, hist, s)
            start[s].add(r["start"])
            for t in TASKS:
                assert ids.setdefault(t, r["panels"][t]["ids"]) == r["panels"][t]["ids"]
                assert np.array_equal(
                    flags.setdefault(t, scores[t + "_f"]), scores[t + "_f"]
                )
                data[t].append(scores[t][..., cells])
    assert all(len(v) == 1 for v in start.values())
    for t in TASKS:
        x = np.stack(data[t]).reshape(
            len(arms), len(seeds), len(flags[t]), 2, len(FIELDS)
        )
        dump(
            f"student-{m}-{t}",
            arms,
            dict(grade=x, masks=flags[t]),
            dict(
                grade=(list(FIELDS),),
                masks=(["s0", "s1", "conflict", "hidden", "use"],),
            ),
        )


def digit_panel(m, pilot):
    from v4.digit_effects import ORDER, READOUT
    from v4.inherit_inputs import SEEDS
    from v4.draft_check import NAMES

    source = DOC / "inherit_digit"
    if pilot:
        if not (source / "results" / f"{m}_screen.json").is_file():
            return
    elif not any(
        json.loads((DOC / "inheritance" / f"{who}_screen.json").read_text())["advance"]
        for who in WRITERS
    ):
        return
    advance = (not pilot or (source / "results" / f"{m}_all.json").is_file()) and any(
        json.loads((source / "results" / f"{who}_screen.json").read_text())["advance"]
        for who in WRITERS
    )
    stage = "all" if advance else "screen"
    record = source / "results" / f"{m}_{stage}.json"
    verify(record)
    report = json.loads(record.read_text())
    assert report["reader"] == m and report["stage"] == stage
    assert report["analysis"] == verify(ROOT / "src/v4/digit_effects.py")
    seeds = SEEDS if advance else SEEDS[:1]
    data = defaultdict(list)
    flags, ids = {}, {}
    start = defaultdict(set)
    cells = [NAMES.index(k) for k in READOUT]
    for hist in ORDER:
        digit = hist in ("JF", "JL")
        study = "inherit_digit" if digit else "inheritance"
        for s in seeds:
            tag = f"{m}_{hist}_{s}"
            scores, r = read(study, tag)
            proof = DOC / study / "checks" / (tag + ".json")
            assert verify(proof) == report["checks" if digit else "parent"][tag]
            assert (r["reader"], r["arm"], r["seed"]) == (m, hist, s)
            start[s].add(r["start"])
            for t in TASKS:
                assert ids.setdefault(t, r["panels"][t]["ids"]) == r["panels"][t]["ids"]
                assert np.array_equal(
                    flags.setdefault(t, scores[t + "_f"]), scores[t + "_f"]
                )
                data[t].append(scores[t][..., cells])
    assert all(len(v) == 1 for v in start.values())
    for t in TASKS:
        x = np.stack(data[t]).reshape(
            len(ORDER), len(seeds), len(flags[t]), 2, len(READOUT)
        )
        dump(
            f"digit-{m}-{t}",
            ORDER,
            dict(grade=x, masks=flags[t]),
            dict(
                grade=(list(READOUT),),
                masks=(["s0", "s1", "conflict", "hidden", "use"],),
            ),
        )


def headings(m, pilot):
    from v4.head_math import ARMS, SEEDS, TESTS
    from v4.head_math_check import FIELDS

    source = DOC / "numerical_headings"
    if pilot and not (source / f"{m}_1.json").is_file():
        return
    n = (
        3
        if not pilot
        and any(
            json.loads((source / f"{q}_1.json").read_text())["advance"] for q in WRITERS
        )
        else 1
    )
    record = source / f"{m}_{n}.json"
    verify(record)
    evidence = json.loads(record.read_text())
    assert list(SEEDS[:n]) == evidence["seeds"]
    results = load("numerical_headings", m, ARMS, SEEDS[0], n)
    for tag, h in evidence["sources"].items():
        assert verify(source / "checks" / (tag + ".json")) == h
    for t in TESTS:
        a = results[t]
        assert a.shape[:2] == (3, n) and a.shape[3:] == (2, 2, 3, len(FIELDS))
        dump(
            f"title-{m}-{t}",
            ARMS,
            dict(grade=a[..., :8], prob=a[..., 8:]),
            dict(grade=(list(FIELDS[:8]),), prob=(list(FIELDS[8:]), 65535)),
        )


def stopping(m, n):
    from v4.line_data import FLAGS, ARMS, SEEDS

    assert SEEDS[0] == 174001 and ARMS == ("forkF", "forkL", "sym")
    inputs = [
        json.loads((DOC / "line_stop/inputs" / (writer + ".json")).read_text())
        for writer in ("o37", "qwen3")
    ]
    assert inputs[0]["id_digest"] == inputs[1]["id_digest"]
    grades = load("line_stop", m, ARMS, SEEDS[0], n)
    reference = json.loads((DOC / "line_stop" / f"{m}_{n}.json").read_text())
    verify(DOC / "line_stop" / f"{m}_{n}.json")
    assert len(reference["references"]) == 3 * n
    for name, expected in reference["references"].items():
        assert verify(DOC / "line_stop" / "checks" / (name + ".json")) == expected
    for t in TASKS:
        x, f, prior = grades[t], fixed(grades[t + "_flags"]), grades[t + "_raw"]
        assert x.shape == (3, n, WIDTH[t], 2, 2, 2, 4) and f.shape == (WIDTH[t], 2, 11)
        assert prior.shape == (3, n, WIDTH[t], 2, 2)
        # Verify all solver flags in original question order. Each writer
        # shares its blinded permutation with its own path and transfer data.
        assert np.array_equal(f, PARSER_FLAGS.setdefault(t, f.copy()))
        dump(
            f"stop-{m}-{t}",
            ARMS,
            dict(grade=x, prior=prior[..., None], raw=f[:, 0], line=f[:, 1]),
            dict(
                grade=(["correct", "wrong", "parsed", "ended"],),
                prior=(["correct"],),
                raw=(list(FLAGS),),
                line=(list(FLAGS),),
            ),
        )


def transfer_history(m, pilot):
    from v4 import (
        checked_bank as b,
        checked_grade as grader,
        checked_sources as src,
        checked_data as d,
    )
    from tiebench import hx

    root = src.OUT

    def json_at(path):
        verify(path)
        return json.loads(path.read_bytes())

    if pilot and not b.paths(m, src.SEEDS[0])[1].exists():
        return
    expand = False
    if not pilot or (root / (m + "_all.json")).is_file():
        for tag in src.MODELS:
            pilot_bank = json_at(b.paths(tag, src.SEEDS[0])[1])
            if (
                pilot_bank["eligible"]
                and json_at(root / (tag + "_pilot.json"))["advance"]
            ):
                expand = True
    seeds = src.SEEDS if expand else src.SEEDS[:1]
    reg = json_at(d.STAMP)
    seen = []
    banks = {}
    lessons = []
    for seed in seeds:
        f, p = b.paths(m, seed)
        if not p.exists() and not json_at(b.paths(m, seeds[0])[1])["eligible"]:
            break
        ref = json_at(p)
        banks[seed] = ref
        assert (
            ref["teacher"] == m and ref["student"] == b.other(m) and ref["seed"] == seed
        )
        assert ref["file"] == sha(f.read_bytes())
        records, labels = d.cache.decode(f)
        assert hx(records) == ref["inputs"] and hx(labels) == ref["logged"]
        assert reg["summary"]["ordered_ids"] == ref["identities"]
        assert len(labels) == sum(
            reg["summary"]["counts"][h] for h in ("ties", "singles")
        )
        assert ref["kept"] == len(records) == sum(int(y[-1]) for y in labels)
        t = np.asarray(labels, int)
        assert t.ndim == 2 and t.shape[1] == 9
        assignments = t[:, 1:5].reshape(-1, 2, 2).transpose(1, 0, 2)
        assert np.isin(assignments, [0, 1, 2]).all()
        fields = ["left", "right", "tie", "valid", "matched", "changed", "kept"]
        both = [
            np.broadcast_to(t[:, j][None, :, None], assignments.shape)
            for j in (0, 5, 6, 7, 8)
        ]
        lessons.append(np.stack([assignments == 0, assignments == 1, *both], axis=-1))
        seen.append(ref["eligible"])
    dump(
        f"lesson-{m}-gsm",
        ("F", "L"),
        dict(grade=np.stack(lessons, axis=1)),
        dict(grade=(fields,)),
    )
    if not all(seen):
        return
    stage = "all" if expand else "pilot"
    path = root / (m + "_" + stage + ".json")
    if pilot and not path.is_file():
        return
    report = json_at(path)
    assert (
        report["teacher"] == m
        and report["reader"] == b.other(m)
        and report["stage"] == stage
    )
    flags = {}
    table = defaultdict(list)
    ids = {}
    for seed in seeds:
        for arm in src.ARMS:
            name = f"{m}_{arm}_{seed}"
            records, proof = read("checked_transfer", name)
            assert proof["program"] == verify(ROOT / "src/v4/checked_grade.py")
            assert verify(grader.CHECKS / (name + ".json")) == report["checks"][name]
            assert proof["bank"] == verify(b.paths(m, seed)[1])
            assert proof["reader"] == b.other(m) and (
                proof["teacher"],
                proof["arm"],
                proof["seed"],
            ) == (m, arm, seed)
            assert proof["fields"] == list(grader.NAMES)
            for t in d.DOMAINS:
                x, z = records[t], records[t + "_f"]
                rec = proof["panels"][t]
                assert np.array_equal(flags.setdefault(t, z), z)
                assert ids.setdefault(t, rec["ids"]) == rec["ids"]
                assert (
                    rec["totals"] == x.sum(0).tolist()
                    and rec["flags"] == z.sum(0).tolist()
                )
                table[t].append(x)
    for t, z in table.items():
        short = "short" if t == "svamp_one" else t
        scores = (
            np.stack(z).reshape(len(seeds), len(src.ARMS), *z[0].shape).swapaxes(0, 1)
        )
        dump(
            f"relay-{m}-{short}",
            src.ARMS,
            dict(grade=scores, masks=flags[t]),
            dict(grade=(list(grader.NAMES),), masks=(["s0", "s1", "hidden"],)),
        )


def pack(quick):
    TEMP.mkdir(parents=True, exist_ok=True)
    HEADS.clear()
    ORDERS.clear()
    CASE_DIGESTS.clear()
    PARSER_FLAGS.clear()
    HASHES.clear()
    n = 1 if quick else 3
    for m in WRITERS:
        one("one_operation", "one", m, A, 174001, n)
        math_data(m, n, "path", A + ("base",))
        math_data(m, n, "trace", TR[:5] if quick else TR)
        replay(m, n)
        stock(m, quick)
        spoken(m, quick)
        alternative(m, quick)
        controlled(m, n)
        students(m, quick)
        digit_panel(m, quick)
        headings(m, quick)
        transfer_history(m, quick)
        if not quick or (DOC / "line_stop" / f"{m}_{n}.json").is_file():
            stopping(m, n)
        one(
            "paired_instructions",
            "paired",
            m,
            A[:2] if quick else ("forkF", "forkL", "sym"),
            178001,
            n,
        )
        one(
            "paired_instructions", "ordinary", m, TR[:2] if quick else TR[:5], 176001, n
        )
    for m in ("gr8", "q314"):
        if quick and not (DOC / "single_trace" / (m + "_extra.json")).is_file():
            continue
        math_data(m, 1, "trace", TR[:3])
    desc = dict(version=2, pilot=quick, prompts=MODES, files=HEADS)
    (TEMP / "panels_grade.json").write_text(
        json.dumps(desc, sort_keys=True, separators=(",", ":")) + "\n"
    )
    print(len(HEADS), "panels from", len(HASHES), "verified grade files")
    return sorted(TEMP / (name + ".npz") for name in HEADS) + [
        TEMP / "panels_grade.json"
    ]


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    pack(args.pilot)
