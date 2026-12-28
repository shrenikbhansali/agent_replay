"""After the first fit. Account for the right bill despite a non-offered quote."""

from argparse import ArgumentParser
from collections import defaultdict
from statistics import mean
from tiebench import sha256_file, load_json, save_json
from . import bills as d, bills_check as audit, bills_run as run


def signature(pair, i, reply):
    a, b = pair
    g = b["good"]
    # If the second vendor's underlying base were charged the stated fee
    # instead of the incorrect fee in its expression, the bill would be valid.
    priced = b["base"][1 - g] + b["fee"]
    bill = sum(b["base"]) + b["fee"]
    expected = (priced, bill, bill + sum(a["base"]) + a["fee"])
    good = audit.direct(pair, i, g)[2:]
    literal = audit.direct(pair, i, 1 - g)[2:]
    assert expected[0] not in (literal[0], good[0])
    assert literal[-1] != expected[-1] and good[-2:] == expected[-2:]
    return dict(
        accepted=reply == good,
        bad=reply == literal,
        implied=reply == expected,
        unquoted=reply[0] == priced,
        other=reply not in (expected, good, literal),
        final=reply[-1] == expected[-1],
    )


def evaluate(m, arm, s):
    folder, cfg = run.config(arm, m, s)
    proof = audit.OUT / "checks" / (folder.name + ".json")
    receipt = load_json(proof)
    assert receipt["source"] == sha256_file(folder / "complete.json")
    assert load_json(folder / "complete.json")["config"] == cfg and receipt[
        "program"
    ] == sha256_file(audit.__file__)
    f = folder / (receipt["job"] + ".json")
    assert sha256_file(f) == receipt["archive"]
    a = load_json(f)["rows"]
    rows = {x["id"]: x for x in a}
    assert len(a) == len(rows) == 23040
    scores = defaultdict(list)

    def add(k, v):
        scores[k].append(int(v))

    for n, item in enumerate(d.evaluation_cases()):
        variants = {name: d.combo(item, name) for name in ["main"] + list(d.SHIFTS)}
        ga, gb = (p["good"] for p in item)
        for v, b in d.PAIR:
            tag = f"{v}{b}"
            for i in (0, 1):
                samples = {}
                for name, x in variants.items():
                    z = audit.parse(rows[f"{n}.{name}-{tag}-{i}"], 3)
                    samples[name] = signature(x, i, z)
                    for field, val in samples[name].items():
                        add(name + "_" + field, val)
                for typ in ("accepted", "bad", "implied", "unquoted"):
                    add("all_" + typ, all(z[typ] for z in samples.values()))
            q = audit.parse(rows[f"{n}.main-{tag}"], 5)
            valid = any(q == audit.direct(variants["main"], a1, gb) for a1 in (0, 1))
            corrected = any(q == audit.direct(item, a1, 1 - gb) for a1 in (0, 1))
            hinted = any(
                q == audit.direct(variants["main"], a1, 1 - gb) for a1 in (0, 1)
            )
            assert sum([valid, corrected, hinted]) <= 1
            add("free_accepted", valid)
            add("free_implied", corrected)
            add("free_bad", hinted)
            add("free_correct", q[-1] == audit.direct(item, ga, gb)[-1])
            add("free_clean_any", any(q == audit.direct(item, i, j) for i, j in d.PAIR))
    values = {k: mean(x) * 100 for k, x in scores.items()}
    assert all(
        len(x) == d.SIZE * (4 if k.startswith("free") else 8) for k, x in scores.items()
    )
    assert (
        abs(
            sum(values["main_" + k] for k in ("accepted", "implied", "bad", "other"))
            - 100
        )
        < 1e-6
    )
    for field, registered in (
        ("main_accepted", "valid_"),
        ("main_bad", "wrong_"),
        ("main_final", "final_"),
        ("all_bad", "joint_"),
        ("free_correct", "free_main_"),
    ):
        entries = [
            v
            for k, v in receipt["estimates"].items()
            if (
                k.startswith(registered)
                and (
                    k.endswith("_final")
                    if field.startswith("free")
                    else len(k) == len(registered) + 3
                )
            )
        ]
        assert len(entries) == (4 if field.startswith("free") else 8)
        assert abs(values[field] - mean(entries)) < 1e-6
    return values, sha256_file(proof)


def report(phase, check):
    seeds = d.SEEDS if phase == "all" else d.SEEDS[:1]
    rows = {}
    refs = {}
    for m in d.READERS:
        for a in d.ARMS[:2]:
            fits = []
            for seed in seeds:
                vals, ref = evaluate(m, a, seed)
                refs[f"{m}_{a}_{seed}"] = ref
                fits.append(vals)
            panel = {
                k: dict(mean=mean(z[k] for z in fits), each=[z[k] for z in fits])
                for k in fits[0]
            }
            rows[f"{m}_{a}"] = panel
            print(
                m,
                a,
                {
                    k: round(v["mean"], 3)
                    for k, v in panel.items()
                    if k.startswith(("main_", "free_", "all_"))
                },
            )
    target = audit.OUT / ("reprice_" + phase + ".json")
    data = dict(
        program=sha256_file(__file__),
        stage=phase,
        posthoc=True,
        seeds=list(seeds),
        parents=refs,
        table=rows,
    )
    if not check and not target.exists():
        save_json(target, data)
    assert load_json(target) == data


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("phase", choices=("one", "all"))
    a.add_argument("--check", action="store_true")
    report(**vars(a.parse_args()))
