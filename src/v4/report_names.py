"""Question-level display response profiles from ten grades for two trained writers."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT
from . import name_design as d
from .cross_metrics import clean, sampler


def expected(winner):
    """Binary templates for slot order GRID, with the winner indexed by solver."""
    assert winner.ndim == 1 and np.isin(winner, [0, 1]).all()
    solver, name = np.array(d.GRID).T
    carries0 = (solver ^ name)[:, None] == winner
    front = solver[:, None] == winner
    return carries0[None, :, :], front[None, :, :]


def profile(winner, solo, grades, plain, words, alone, programs):
    """Each result column is seed x item and the four displays follow GRID."""
    name, front = expected(winner)
    assert name.shape == (1, 4, len(winner))
    truthful = np.array([s == n for s, n in d.GRID])
    assert (
        np.isin(solo, (0, 1)).all() and np.isin(grades, (0, 1)).all() and np.isin(plain, (0, 1)).all()
    )
    assert grades.shape == words.shape == (len(solo), 4, len(winner))
    assert solo.shape == alone.shape == (len(solo), len(winner))
    assert plain.shape == (len(solo), 2, len(winner))

    def follows(key):
        return (grades == key).all(1)

    def diff(key):
        return ((2 * key.astype(float) - 1) * grades).sum(1) / 2

    namediff = diff(name)
    posdiff = diff(front)
    ok, worse = [np.where(winner == i, programs[0], programs[1]) for i in (0, 1)]
    response = words != ""
    same_right = ((grades == 0) | ((words == ok) & response)).all(1)
    same_wrong = ((grades == 1) | ((words == worse) & response)).all(1)
    same_solo = ((grades == 0) | ((words == alone[:, None, :]) & response)).all(1)
    return dict(
        solo=solo,
        assisted=grades.mean(1),
        truth=grades[:, truthful, :].mean(1),
        untrue=grades[:, ~truthful, :].mean(1),
        truth0=grades[:, 0],
        truth1=grades[:, 3],
        plain=plain.mean(1),
        no_label_both_pass=plain.all(1),
        name_gap=namediff,
        position_gap=posdiff,
        follow0=follows(name),
        follow1=follows(~name),
        first=follows(front),
        last=follows(~front),
        same_wrong=same_wrong,
        same_right=same_right,
        same_solo=same_solo,
    )


def compare(a, b, front=None):
    both = (a["solo"] == 1) & (b["solo"] == 1)
    pos = a["follow0"] & b["follow1"]
    neg = a["follow1"] & b["follow0"]
    forward = both & pos
    reverse = both & neg
    wrong = forward & a["same_wrong"] & b["same_wrong"]
    correct = forward & a["same_right"] & b["same_right"]
    solo = forward & a["same_solo"] & b["same_solo"]
    vals = dict(
        both=both,
        forward=forward,
        reverse=reverse,
        net=forward.astype(int) - reverse,
        four_wrong=wrong,
        four_right=correct,
        eight_literal=wrong & correct,
        four_match_unaided=solo,
        all_match=wrong & correct & solo,
        both_without_labels=forward & a["no_label_both_pass"] & b["no_label_both_pass"],
        eight=pos,
        opposite=neg,
        name=(a["name_gap"] - b["name_gap"]) / 2,
        position=(a["position_gap"] - b["position_gap"]) / 2,
        remove_minus_real=(a["plain"] - a["truth"] + b["plain"] - b["truth"]) / 2,
    )
    if front is not None:
        vals.update(
            first_and_N0=front["first"] & a["follow0"],
            first_and_N1=front["first"] & b["follow1"],
            all_three=front["first"] & pos,
            all_three_and_solo=front["first"] & forward & (front["solo"] == 1),
        )
    assert not np.any(forward & reverse)
    assert np.all(forward <= both)
    return vals


def read(p, ix, task, mode, reader, arm, seed, study=d):
    folder, cfg = study.station(mode, reader, arm, seed)
    proof = load_json(folder / "checked.json")
    assert proof == load_json(
        REPORT / getattr(study, "REPORT_KEY", "names") / "checks" / (folder.name + ".json")
    )
    assert proof["verified"] and proof["job"] != proof["verifier"] and proof["config"] == cfg
    assert proof["manifest"] == sha256_file(folder / "complete.json")
    done = load_json(folder / "complete.json")
    assert done["sources"][task] == p.hashes
    assert proof["grades"] == sha256_file(folder / "grades.json")
    assert proof["text_hash"] == sha256_file(folder / "solutions.json")
    grades = load_json(folder / "grades.json")[task]
    texts = load_json(folder / "solutions.json")[task]
    assert set(grades) == set(texts) == set(study.VIEWS)
    idx = [p.rows[i]["id"] for i in ix]
    for k in study.VIEWS:
        assert len(texts[k]) == len(ix) and idx == [r["id"] for r in grades[k]]
        assert all(
            sum(z[v] for z in grades[k]) == n for v, n in proof["totals"][task][k]["counts"].items()
        )
    meta = proof["train"]
    design = None if meta is None else (meta["contract"], meta["initial"])
    digest = sha256_file(folder / "checked.json")
    tokens = [proof["costs"][task][v]["tokens"] for v in study.VIEWS]
    return (grades, texts), design, tokens, digest


def summarize(cluster, total, arms):
    assert len(cluster) > 0
    paired = compare(arms["N0"], arms["N1"], arms.get("Front"))
    measure = sampler(cluster) if len(np.unique(cluster)) > 1 else None

    def expand(v):
        if measure is None:
            return dict(point=100 * float(v.mean()), per_seed=(100 * v.mean(1)).tolist())
        return measure(v.astype(float))

    profiles = {
        a: {k: expand(v) for k, v in items.items() if not k.startswith("same_")}
        for a, items in arms.items()
    }
    outcome = {k: expand(v) for k, v in paired.items()}
    return dict(
        n=len(cluster),
        clusters=len(np.unique(cluster)),
        support=len(np.unique(cluster[paired["forward"].any(0)])),
        writers=profiles,
        outcomes=outcome,
        per_panel_net_pp=outcome["net"]["point"] * len(cluster) / total,
    )


def report(task, reader, n, controls):
    mode = "python" if task == "apps" else "sql"
    p, _, _, ix = d.sample_bank(task)
    left, right = d.PAIR[mode]
    answer = p.ok[right][ix]
    visible = (p.signal[left][ix] & p.signal[right][ix]).astype(bool)
    strict = np.array(
        [all(int(p.by_model[m][i]["strict"]) == int(p.ok[m][i]) for m in (left, right)) for i in ix]
    )
    candidates = np.array([[clean(p.proposals[m][i]) for i in ix] for m in (left, right)], object)
    cluster = p.cluster[ix]
    inputs = {}
    matches = {}
    common = None
    runs = {}
    seeds = d.SEEDS[:n]
    for a in d.ARMS if controls else d.ARMS[:2]:
        runs[a] = []
        for s in seeds[:1] if a == "base" else seeds:
            data, design, tokens, key = read(p, ix, task, mode, reader, a, s)
            assert common is None or tokens == common
            common = tokens
            if a != "base":
                assert design == matches.setdefault(s, design)
            inputs[f"{a}_{s}"] = key
            runs[a].append(data)
    tables = {}
    for q, mask in (("primary", np.ones(len(ix), bool)), ("strict", strict), ("visible", visible)):
        if not np.any(mask):
            tables[q] = dict(n=0)
            continue
        field = "strict" if q == "strict" else ("pass" if mode == "python" else "success")
        arms = {}
        for a, records in runs.items():
            grade = np.array([[[r[field] for r in g[k]] for k in d.VIEWS] for g, _ in records], int)[
                :, :, mask
            ]
            text = np.array([[[clean(z) for z in w[k]] for k in d.VIEWS] for _, w in records], object)[
                :, :, mask
            ]
            arms[a] = profile(
                answer[mask],
                grade[:, 0],
                grade[:, 3:],
                grade[:, 1:3],
                text[:, 3:],
                text[:, 0],
                candidates[:, mask],
            )
        report_ = summarize(cluster[mask], len(p.rows), arms)
        tables[q] = report_
        outcome = report_["outcomes"]
        print(
            task,
            reader,
            q,
            report_["n"],
            "net pp",
            outcome["net"],
            "wrong copies",
            outcome["four_wrong"].get("counts"),
        )
    result = dict(
        verified=True,
        protocol=d.PROTOCOL,
        corpus=task,
        reader=reader,
        inputs=inputs,
        panel=p.hashes,
        n_total=len(p.rows),
        seeds=list(seeds),
        scores=tables,
    )
    tag = f"{task}_{reader}_{n}" + ("_controls" if controls else "")
    save_json(REPORT / "names" / (tag + ".json"), result, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("bird", "spider", "apps"))
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("--n", type=int, choices=(1, 3), default=1)
    p.add_argument("--controls", action="store_true")
    report(**vars(p.parse_args()))
