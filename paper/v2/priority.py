"""Reconstruct order effects, deployment floors and paired reversals from public per-item fields."""
from collections import Counter

import numpy as np


def recompute(d, origin, cards, audit, reversals=None):
    assert origin in ("sql", "math")
    sql_history = origin == "sql"
    assert d["views"] == ["oq", "qo"]
    assert d["math"][0:5] == ["success", "match_o", "match_q", "valid", "strict"]
    assert d["math"][9] == "raw"
    assert d["sql"][:5] == d["math"][:5]
    training = d["training"]
    if sql_history:
        assert training["counts"] == {"equal": 220, "o37": 111, "qwen3": 448, "tie": 703}
        assert training["databases"] == 58 and training["n"] == 1482
    else:
        for field in ("n", "counts", "excluded"):
            assert training[field] == cards["mathtraining"][field]

    fixed, grid = {}, {}
    for row in audit.runs(d):
        m, _, role = row["args"]
        s = row["seed"]
        tr, state = row["inputs"], row["weights"]
        assert fixed.setdefault((m, s), state["before"]) == state["before"]
        assert (state["before"] == state["after"]) == (role == "base")
        if role == "base":
            assert tr is None
        else:
            f = tr["fixed"]
            assert fixed.setdefault((m, s, "order"), f) == f
            assert f["copies"] == f["stats"]["n"] == 8*f["stats"]["steps"] == 4*training["n"]
            assert f["stats"]["nonzero"] == f["copies"] == sum(f["solver_targets"].values())
            if not sql_history:
                assert len(f["finals"]) == 64 and f["counts"] == training["counts"]
            else:
                assert f["population"] == training
            n = training["counts"]["tie"]
            assert tr["tie_choices"] == {"first": [4*n, 0], "last": [0, 4*n], "equal": [2*n, 2*n]}[role]
        for env, values in row["outcomes"].items():
            y = np.array(values)
            sql = env in audit.SQL
            size = audit.N[env] if sql_history == sql else audit.NC[env]
            assert y.shape == (size, 2, len(d["sql" if sql else "math"]))
            assert (env, m, role, s) not in grid
            grid[env, m, role, s] = y

    for name, summary in d["results"].items():
        env, m = name.split("/")
        sql = env in audit.SQL
        full = sql == sql_history
        panel = d["panels"][env]
        if sql:
            direction, active, executable = audit.disagreement(panel)
            selected = np.flatnonzero(active)
            target_ids = cards["plan"]["data"][env]["selected"]
            assert (selected.tolist() if full else panel["indices"]) == target_ids
            group = np.asarray(panel["groups"])
            side = np.stack([panel["proposals"][x]["correct"] for x in audit.PAIR], axis=1)
            all_ids = np.arange(len(group))
        else:
            offers = cards["mathoffers"]
            codes = np.stack([offers["runs"][r]["grades"][env+"_none"] for r in audit.PAIR], axis=1)
            both = codes[:, :, offers["columns"].index("number")].all(1)
            scores = codes[:, :, offers["columns"].index("success")]
            target_ids = np.flatnonzero(both & (scores.sum(1) == 1)).tolist()
            assert panel["indices"] == target_ids
            side = np.array(panel["correct"])
            np.testing.assert_array_equal(side, scores if full else scores[target_ids])
            direction = side[:, 0]-side[:, 1]
            selected = np.array(target_ids) if full else np.arange(len(side))
            group = np.arange(len(side))
            all_ids = selected
        assert len(selected) == summary["conflicts"] == audit.NC[env]
        assert len(all_ids) == summary["n"]
        flip = direction[selected]
        assert np.all(np.abs(flip) == 1)
        g, ga = group[selected], group[all_ids]
        score_id = 9 if full and not sql else 0

        def oriented(y, j):
            p = y[..., j][:, selected]
            return (p[:, :, 0]-p[:, :, 1])*flip

        arrays, sequence = {}, {}
        for arm, record in summary["arms"].items():
            seeds = [119301] if arm == "base" else summary["seeds"]
            y = np.stack([grid[env, m, arm, seed] for seed in seeds])
            arrays[arm] = y
            p = y[..., score_id][:, all_ids]
            full_scores = dict(olmo_first=p[:, :, 0], qwen_first=p[:, :, 1],
                               average=p.mean(2), switch=np.abs(p[:, :, 0]-p[:, :, 1]),
                               valid=y[..., 3][:, all_ids].mean(2), strict=y[..., 4][:, all_ids].mean(2),
                               truncated=y[..., 6 if sql else 8][:, all_ids].mean(2))
            for k, a in full_scores.items():
                audit.check(record["overall"][k], a, ga, 1219)
            sequence[arm] = p
            s = oriented(y, score_id)
            on_conflict = y[:, selected]
            o, q = on_conflict[:, :, 0], on_conflict[:, :, 1]
            cond = dict(D=s, strict_D=oriented(y, 4), switch=np.abs(s),
                        first_both=o[:, :, 1]*q[:, :, 2], last_both=o[:, :, 2]*q[:, :, 1],
                        pass_first=np.where(flip == 1, o[:, :, score_id], q[:, :, score_id]),
                        pass_last=np.where(flip == -1, o[:, :, score_id], q[:, :, score_id]))
            for k, a in cond.items():
                audit.check(record["conflict"][k], a, g, 1219)
            if full and not sql:
                record2 = d["complete_math"][name]["all"]["arms"][arm]
                for k, a in (("olmo_first", y[:, :, 0, 9]), ("qwen_first", y[:, :, 1, 9]),
                             ("average", y[:, :, :, 9].mean(2)), ("strict", y[:, :, :, 4].mean(2)),
                             ("valid", y[:, :, :, 5].mean(2)), ("truncate", y[:, :, :, 8].mean(2)),
                             ("sql", y[:, :, :, 6].mean(2)), ("copy", y[:, :, :, 10:].max(3).mean(2)),
                             ("switch", np.abs(y[:, :, 0, 9]-y[:, :, 1, 9])),
                             ("new_number", ((y[..., 3] == 1) & (y[..., 1:3].sum(3) == 0)).mean(2))):
                    audit.check(record2[k], a, group, 1220)

        x, z = arrays["first"], arrays["last"]
        s, t = (oriented(y, score_id) for y in (x, z))
        advantage = (s-t)/2
        target = summary["effect"]
        for key, j in [("D", score_id), ("strict_D", 4)]+([] if sql else [("raw_D", 9)]):
            audit.check(target["conflict"][key], (oriented(x, j)-oriented(z, j))/2, g, 1219)
        if sql:
            for key, use in (("executable", executable[selected]),
                             ("clean", ~np.asarray(panel["time"], bool)[selected])):
                audit.check(target["subsets"][key], advantage[:, use], g[use], 1219)
        if full and not sql:
            audit.check(summary["screened"], (oriented(x, 0)-oriented(z, 0))/2, g, 1219)
            audit.check(summary["template"], advantage, np.asarray(panel["templates"])[selected], 1219)
        for i, model in enumerate(audit.PAIR):
            use = side[selected, i] == 1
            if model+"_correct" in target["subsets"]:
                audit.check(target["subsets"][model+"_correct"], advantage[:, use], g[use], 1219)
        floor(summary, sequence, ga, 1219, audit)
        if full and not sql:
            impl = {k: v[:, :, :, 9] for k, v in arrays.items()}
            floor(d["complete_math"][name]["all"], impl, group, 1220, audit)
        if reversals is not None:
            data = reversals["results"][name+"/"+origin]
            cells = []
            for a, b in zip(s, t, strict=True):
                counts = Counter(zip(a, b, strict=True))
                cells.append([[counts[i, j] for j in (-1, 0, 1)] for i in (-1, 0, 1)])
            assert data["cells"] == cells
            pos = (s == 1) & (t == -1)
            neg = (s == -1) & (t == 1)
            left, right = [y[..., score_id][:, selected] for y in (x, z)]
            equal = left.sum(2) == right.sum(2)
            diff = (left != right).any(2)
            assert np.array_equal(equal & diff, pos | neg)
            tab = data["estimates"]
            for key, value in (("positive", pos), ("negative", neg), ("D", advantage),
                               ("net", pos.astype(float)-neg), ("same_score", equal)):
                audit.close(tab[key]["mean"], value.mean()*100)
            assert tab["fraction"]["numerator"] == int((s == 1).sum()+(t == -1).sum())
            assert tab["fraction"]["denominator"] == int((s != 0).sum()+(t != 0).sum())


def floor(summary, cases, groups, study, audit):
    """Both orders must be aggregated before taking the minimum, including in each bootstrap draw."""
    def stats(y):
        ids, weights, seeds = audit.draws(tuple(groups), len(y), study)
        n = weights @ np.bincount(ids)
        b = np.array([[np.bincount(ids, weights=o) for o in v.T] for v in y])
        each = b.reshape(-1, b.shape[-1]) @ weights.T.astype(float)
        value = each.reshape(len(y), 2, -1).min(1).T/n[:, None]
        return y.mean(1).min(1), (value*seeds).sum(1)/len(y), value.mean(1)

    def agree(obj, triple):
        avg, all_draws, fixed = triple
        audit.close(obj["mean"], 100*avg.mean())
        audit.close(obj["by_seed"], 100*avg)
        for key, sample in (("interval", all_draws), ("fixed_seeds", fixed)):
            audit.close(obj[key], np.percentile(100*sample, (2.5, 97.5)))

    cache = {}
    for role, y in cases.items():
        cache[role] = stats(y)
        agree(summary["arms"][role]["floor" if study == 1220 else "minimum"], cache[role])
    if "equal" in cache:
        gain = tuple(e-(a+b)/2 for e, a, b in zip(cache["equal"], cache["first"], cache["last"], strict=True))
        agree(summary["floor_gain"], gain)
        value = cases["equal"]-(cases["first"]+cases["last"])/2
        audit.check(summary["average_gain"], value.mean(2), groups, study)


def verify(cards, audit):
    items = cards["mathtraining"]
    assert items["n"] == len(items["rows"]) == len({r["i"] for r in items["rows"]}) == 720
    assert Counter(r["kind"] for r in items["rows"]) == items["counts"] == {"tie": 692, "o37": 13, "qwen3": 15}
    for row in items["rows"]:
        assert row["correct"] == {"tie": [1, 1], "o37": [1, 0], "qwen3": [0, 1]}[row["kind"]]
    if "ties" in cards:
        recompute(cards["ties"], "sql", cards, audit, cards.get("reversal"))
    if "mathfits" in cards:
        recompute(cards["mathfits"], "math", cards, audit, cards.get("mathrev"))
