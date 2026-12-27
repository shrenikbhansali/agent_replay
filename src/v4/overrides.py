"""Reader success in isolation, failure with assistance, and reversal by slot."""

import argparse
import hashlib
import random
from itertools import product
import numpy as np
from tiebench import hx, load_json, sha256_file, save_json
from . import ARCHIVE, ORAL, ROOT, REPORT
from .banks import load_panel
from .report_parity import intstats, summary
from .writer_transitions import SETS
from .forecast import prior_run

PLAN = ROOT / "prereg/v4_overrides.md"
LINEUPS = dict(bird=("orig", "upg"), lcb=("orig", "upg"), tab=("orig",))
HISTORIES = {"first": "first_stress", "last": "last_stress"}
TAB = ("logged_cap", "m1_redraw_cap", "logged_real", "m1_redraw_real")


def stress_digest(seed, first, last):
    """The TabMWP digest records ordered targets, so explicitly reconstruct the multiset."""
    path = ORAL / "e91_tabmwp_v2/bank_phi14_gr8_train.json"
    assert sha256_file(path) == first["train_bank_sha256"] == last["train_bank_sha256"]
    rng = random.Random(seed)
    rows = load_json(path)
    ties, x, y = ([r for r in rows if r["kind"] == k] for k in ("distinct_tie", "s1_only", "s2_only"))
    for group in (ties, x, y):
        rng.shuffle(group)
    t = min(len(x), len(y), 120)
    pool = ties[:350] + x[:t] + y[:t]
    rng.shuffle(pool)
    records = []
    for i, stats in enumerate((first, last)):
        assert stats["n_truncated"] == stats["n_discarded_len"] == stats["n_unaided_kept"] == 0
        assert stats["n_train_items_pool"] == len(pool)
        assert stats["n_assisted_kept"] == len(pool) * 2 // 8 * 8
        selected = pool[: stats["n_assisted_kept"] // 2]
        keys = []
        for row in selected:
            a, b = row["cand_s1"], row["cand_s2"]
            if row["kind"] == "distinct_tie":
                order = (b, a) if i else (a, b)
            else:
                winner = a if row["ok_s1"] else b
                order = (winner, winner)
            for text in order:
                key = hashlib.md5(text.strip().encode()).hexdigest()
                keys.append(f"{row['id']}|{key}\n")
        assert (
            hashlib.sha256("".join(keys).encode()).hexdigest()
            == stats["retained_assisted_target_digest"]
        )
        records.append([sorted(keys[i : i + 8]) for i in range(0, len(keys), 8)])
    assert records[0] == records[1]
    return hx(records[0])


def evidence(task, reader, extra=()):
    if task == "tab":
        folder, tag, key, n, group = "e91_tabmwp_v2", "v2_phi14_gr8_dev", "by_model", 350, "cluster"
    else:
        folder, tag, key, _, n, group = SETS[task]
    main = ROOT / "results/oral" / folder
    seal = load_json(main / f"checked_{tag}.json")
    path = main / f"summary_{tag}.json"
    assert seal["verified"] and sha256_file(path) == seal["summary_sha256"]
    card = load_json(path)
    proof = dict(summary=seal["summary_sha256"], scores={})
    panels = card[key][reader]["arms"]
    if task == "lcb":
        assert card["eval_split"] == "dev"
    conditions = ("first", "last", "base")
    if task == "tab":
        p = load_panel(task, models=("phi14", "gr8"))
        proof["bank"] = p.hashes
        conditions += TAB
    assert not set(conditions).intersection(extra)
    conditions += tuple(extra)
    label = "all_pass" if task == "lcb" else "correct"
    field = "scores_stage2" if task == "lcb" else "scores"
    profile = None
    meta = {}
    runs = {}
    training = {}
    proof["matched"] = {}
    for arm in conditions:
        a = HISTORIES.get(arm, arm) if task == "tab" else arm
        seeds = panels[a]["seeds"]
        assert len(seeds) == (1 if arm == "base" else 3)
        if arm != "base":
            assert seeds == meta.setdefault("seeds", seeds)
        series = []
        for seed in seeds:
            if task == "lcb":
                run = ARCHIVE / "runs/oral" / folder / f"lcb_in_domain_{reader}_{a}_s{seed}__dev"
            else:
                run, _ = prior_run(task, reader, a, seed)
            assert task == "bird" or run.name.endswith("__dev")
            manifest = load_json(run / "checked.json")
            assert manifest["verified"] and manifest["run_id"] == run.name
            if task == "lcb":
                assert manifest["eval_split"] == "dev"
            digest = sha256_file(run / (field + ".json"))
            assert digest == manifest[field + "_sha256"] == card["checked_score_digests"][run.name]
            proof["scores"][run.name] = digest
            if arm in ("first", "last"):
                info = load_json(run / "complete.json")
                assert info["run_id"] == run.name and info["seed"] == seed
                assert info["scores_sha256"] == manifest["scores_sha256"]
                stats = info["train_stats"]
                if arm == "first":
                    training[seed] = stats
                else:
                    matching = ["init_adapter_digest"]
                    if task == "tab":
                        matching += ["retained_prompt_digest", "n_tok_out_epoch", "n_updates"]
                        targets = stress_digest(seed, training[seed], stats)
                    else:
                        matching += [
                            "prompt_sequence_digest",
                            "single_winner_digest",
                            "target_multiset_digest",
                            "n_steps",
                        ]
                        targets = stats["target_multiset_digest"]
                    assert all(training[seed][k] == stats[k] for k in matching)
                    proof["matched"][seed] = dict(
                        keys=matching, aligned=hx([stats[k] for k in matching]), targets=targets
                    )
            scores = load_json(run / (field + ".json"))
            u = scores["unaided"]
            if profile is None:
                profile = [(v["id"], v[group]) for v in u]
                assert len(set(x[0] for x in profile)) == len(profile) == n
                cluster = np.array([str(x[1]) for x in profile])
                if task == "tab":
                    assert [x[0] for x in profile] == [r["id"] for r in p.rows]
                    grades = {"orig": (p.ok["phi14"], p.ok["gr8"])}
                else:
                    keys = (
                        ("ok_qwen3", "ok_o37", "ok_upg")
                        if task == "bird"
                        else ("ok_incumbent", "ok_anchor", "ok_replacement")
                    )
                    x, y, z = [np.array([int(row[k]) for row in u]) for k in keys]
                    grades = dict(orig=(x, y), upg=(z, y))
            assert [(v["id"], v[group]) for v in u] == profile
            part = dict(unaided=[v[label] for v in u])
            for lineup in LINEUPS[task]:
                fields = (
                    ("ord_s1_first", "ord_s2_first")
                    if task == "tab"
                    else (lineup + "_s1", lineup + "_s2")
                )
                digit, exact, num = [], [], []
                for f in fields:
                    rows = scores[f]
                    assert [(v["id"], v[group]) for v in rows] == profile
                    if task != "tab":
                        assert all(
                            tuple(int(r[q]) for q in keys) == (x[i], y[i], z[i])
                            for i, r in enumerate(rows)
                        )
                    digit.append([v[label] for v in rows])
                    if task == "lcb":
                        exact.append(
                            [int(v["exact_copy_slot1"] or v["exact_copy_slot2"]) for v in rows]
                        )
                    if task == "tab":
                        weak = np.where(grades["orig"][0] == 1, 2, 1)
                        exact.append([v[f"copy_s{w}_exact"] for v, w in zip(rows, weak)])
                        num.append([v[f"match_s{w}_num"] for v, w in zip(rows, weak)])
                if task != "tab":
                    part[lineup + "_clipped"] = [
                        int(any(row["prompt_truncated"] for row in w))
                        for w in zip(u, *[scores[f] for f in fields])
                    ]
                else:
                    recs = []
                    for alt, slot in [("conflict_wf", 0), ("conflict_wl", 1)]:
                        mask = grades["orig"][0] != grades["orig"][1]
                        c = scores[alt]
                        assert [r["id"] for r in c] == [r[0] for i, r in enumerate(profile) if mask[i]]
                        new_vector = np.zeros(n, dtype=int)
                        new_vector[mask] = [r[label] for r in c]
                        recs.append(new_vector)
                    part["repeat"] = np.where(
                        grades["orig"][0][None, :], np.array(recs), np.array(recs)[::-1]
                    )
                part[lineup] = digit
                if exact:
                    part[lineup + "_exact"] = exact
                if num:
                    part[lineup + "_num"] = num
            series.append(part)
        runs[arm] = {k: np.array([s[k] for s in series], int) for k in series[0]}
        recorded = panels[a]["unaided_acc_pct" if task == "tab" else "unaided_pct"]
        np.testing.assert_allclose(runs[arm]["unaided"].mean() * 100, recorded, atol=0.0051)
        assert all(np.isin(z1, [0, 1]).all() for z1 in runs[arm].values())
    return (
        dict(task=task, reader=reader, n=n, inputs=proof, **meta),
        grades,
        cluster,
        runs,
        p if task == "tab" else None,
    )


def resampler(clusters, seeds, draws):
    rng = np.random.default_rng(141812)
    g, ix = np.unique(clusters, return_inverse=True)
    weights = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=draws)
    sw = rng.multinomial(seeds, np.ones(seeds) / seeds, size=draws) / seeds

    def measure(arr):
        rows = np.asarray(arr, float)
        assert rows.shape == (seeds, len(clusters))
        stats = summary(*intstats(rows, (ix, np.ones(len(ix), int)), weights, sw))
        return {k: stats[k] for k in ("point", "ci95", "per_seed", "loco")}

    return measure


def align(z, index):
    assert z.ndim == 3 and z.shape[1] == 2
    return np.where(index, z[:, 1], z[:, 0])


def partition(left, right, first, last, base, lineup):
    x = np.asarray(left, int)
    y = np.asarray(right, int)
    agree = (x == y)[None, :]
    common = first["unaided"] * last["unaided"]
    events = []
    for i, logs in enumerate((first, last)):
        # Slot of the designated solver when winner occupies training-favored slot.
        when = (1 - x) ^ i
        good = align(logs[lineup], when)
        bad = align(logs[lineup], 1 - when)
        support = np.broadcast_to(~agree, good.shape).astype(int)
        drop = good * (1 - bad) * support
        rise = bad * (1 - good) * support
        alone = logs["unaided"]
        flip = drop - rise
        metrics = dict(
            solo=alone,
            given_proposals=logs[lineup].mean(1),
            conflict=support,
            solved_alone=alone * support,
            aligned=good * support,
            opposed=bad * support,
            directional=drop * alone,
            reverse=rise * alone,
            net=flip * alone,
            other=flip * (1 - alone),
            conflict_gap=flip,
            both_solo=common * support,
            both_net=flip * common,
            base_solo=base["unaided"] * support,
            base_net=flip * base["unaided"],
            wrong_assisted=alone * (1 - bad) * support,
            still_wrong=alone * (1 - good) * (1 - bad) * support,
        )
        if lineup + "_clipped" in logs:
            metrics["clipped"] = logs[lineup + "_clipped"]
            metrics["drop_clipped"] = metrics["directional"] * logs[lineup + "_clipped"]
        if "repeat" in logs:
            g = align(logs["repeat"], when)
            b = align(logs["repeat"], 1 - when)
            metrics["repeat_drop"] = g * (1 - b) * alone * support
            metrics["batch_disagreement"] = (np.abs(g - good) + np.abs(b - bad)) * support / 2
        for key in ("exact", "num"):
            if lineup + "_" + key in logs:
                is_copy = align(logs[lineup + "_" + key], 1 - when)
                metrics[key + "_drop"] = drop * alone * is_copy
                metrics[key + "_oppose"] = alone * (1 - bad) * support * is_copy
        np.testing.assert_array_equal(metrics["net"] + metrics["other"], metrics["conflict_gap"])
        np.testing.assert_array_equal(
            metrics["directional"] + metrics["still_wrong"], metrics["wrong_assisted"]
        )
        events.append(metrics)
    # Same problem, same seed, and both trained writers solve it unaided.
    plus = events[0]["directional"] * events[1]["directional"]
    minus = events[0]["reverse"] * events[1]["reverse"]
    for m in events:
        m["joint_reversal"] = plus
        m["opposite_reversal"] = minus
        m["paired_net"] = plus - minus
        if "exact_drop" in m:
            m["joint_exact"] = events[0]["exact_drop"] * events[1]["exact_drop"]
        if "clipped" in m:
            m["joint_clipped"] = plus * np.maximum(events[0]["clipped"], events[1]["clipped"])
        if "repeat_drop" in m:
            m["joint_repeat"] = events[0]["repeat_drop"] * events[1]["repeat_drop"]
    return events


def redraw(p, orig, after):
    strong, weak = p.ok["phi14"], p.ok["gr8"]
    conflict = strong != weak
    shorter = np.array([len(v) < len(w) for v, w in zip(p.proposals["gr8"], p.proposals["phi14"])])
    old, new = orig["orig"], after["orig"]
    loss = old * (1 - new)
    change = (new - old).mean(1)
    copy = after["orig_num"]
    failed = (loss * copy).mean(1) * conflict
    report = dict(
        gap=change,
        old=old.mean(1),
        new=new.mean(1),
        alone_before=orig["unaided"],
        alone_after=after["unaided"],
        conflict=change * conflict,
        other=change * (1 - conflict.astype(int)),
        lost=loss.mean(1),
        gained=((1 - old) * new).mean(1),
        lost_conflict=loss.mean(1) * conflict,
        lost_wrong_number=failed,
        lost_wrong_text=(loss * after["orig_exact"]).mean(1) * conflict,
        lost_wrong_short=failed * shorter * strong,
        lost_both_solo=loss.mean(1) * orig["unaided"] * after["unaided"],
    )
    for i, j in product((0, 1), repeat=2):
        active = (orig["unaided"] == i) & (after["unaided"] == j)
        report[f"solo_{i}{j}"] = change * active
        report[f"n_{i}{j}"] = active
    np.testing.assert_array_equal(sum(report[f"solo_{b}"] for b in ("00", "01", "10", "11")), change)
    np.testing.assert_array_equal(report["gained"] - report["lost"], change)
    return report


def pack(values, measure):
    return {k: measure(arr) for k, arr in values.items()}


def main(task, reader, draws=10000):
    meta, grades, clusters, data, p = evidence(task, reader)
    measure = resampler(clusters, len(meta["seeds"]), draws)
    results = {}
    for line, (a, b) in grades.items():
        first, last = partition(a, b, data["first"], data["last"], data["base"], line)
        combined = {k: (first[k] + last[k]) / 2 for k in first}
        results[line] = dict(
            n_conflict=int((a != b).sum()),
            frequencies={
                k: np.bincount(first[k].sum(0).astype(int), minlength=4).tolist()
                for k in (
                    "both_solo",
                    "joint_reversal",
                    "opposite_reversal",
                    "joint_exact",
                    "joint_repeat",
                    "joint_clipped",
                )
                if k in first
            },
            first=pack(first, measure),
            last=pack(last, measure),
            joint=pack(combined, measure),
            counts={
                arm: {k: z.sum(1).tolist() for k, z in event.items()}
                for arm, event in [("first", first), ("last", last)]
            },
        )
        print(
            task,
            reader,
            line,
            "conflicts",
            results[line]["n_conflict"],
            "of",
            meta["n"],
            {
                k: round(v["point"], 2)
                for k, v in results[line]["joint"].items()
                if k
                in (
                    "solved_alone",
                    "directional",
                    "reverse",
                    "net",
                    "conflict_gap",
                    "both_solo",
                    "both_net",
                    "exact_drop",
                )
            },
        )
    control = {}
    if task == "tab":
        for kind in ("cap", "real"):
            rows = redraw(p, data["logged_" + kind], data["m1_redraw_" + kind])
            control[kind] = pack(rows, measure)
            print(
                kind,
                {
                    k: round(control[kind][k]["point"], 3)
                    for k in (
                        "gap",
                        "alone_before",
                        "alone_after",
                        "lost",
                        "lost_wrong_number",
                        "lost_wrong_short",
                        "solo_11",
                        "solo_10",
                        "solo_01",
                        "solo_00",
                    )
                },
            )
    out = dict(
        **meta,
        protocol=sha256_file(PLAN),
        draws=draws,
        groups=len(np.unique(clusters)),
        conditions=results,
        redraw=control,
    )
    save_json(REPORT / "overrides" / f"{task}_{reader}.json", out, overwrite=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("task", choices=LINEUPS)
    q.add_argument("reader")
    main(**vars(q.parse_args()))
