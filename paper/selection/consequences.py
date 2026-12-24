"""Independent checks on complete tasks, lost rescues and the single-keyword control."""
from collections import defaultdict

import numpy as np


def partitions(cards, audit, family):
    parent = cards["ties" if family == "sql" else "mathfits"]
    rescue = cards[family+"rescue"]
    for env in audit.SQL if family == "sql" else audit.MATH:
        panel = parent["panels"][env]
        sql = env in audit.SQL
        if sql:
            def column(k):
                return np.asarray([panel["proposals"][m][k] for m in audit.PAIR], int).T
            wins, valid = column("correct"), column("valid")
            groups = np.asarray(panel["groups"])
            usable = valid.all(1) & np.asarray(panel["scorable"], bool)
        else:
            wins = np.asarray(panel["correct"], int)
            usable = np.asarray(panel["numeric"]).all(1)
            groups = np.arange(len(wins))
        assert wins.shape == (audit.N[env], 2)
        k = wins.sum(1)
        masks = {"all": k >= 0, "neither": k == 0, "single": k == 1,
                 "double": k == 2, "usable": usable & (k == 0)}
        for model in audit.PAIR:
            table = rescue["results"][env+"/"+model]
            for name, use in masks.items():
                assert table["counts"][name] == {"n": int(sum(use)), "clusters": len(set(groups[use]))}
            seen = defaultdict(dict)
            for row in audit.runs(parent):
                if row["model"] == model:
                    seen[row["args"][-1]][row["seed"]] = np.asarray(row["outcomes"][env])
            seeds = table["seeds"]
            assert sorted(seen["base"]) == [119301]
            assert all(sorted(seen[p]) == seeds for p in ("first", "last", "equal"))
            score, copy = {}, {}
            for p, records in seen.items():
                arr = np.stack([records[119301 if p == "base" else s] for s in seeds])
                score[p] = arr[..., 0 if sql else 9].mean(2)
                flags = arr[..., 1:3] if sql else arr[..., 10:12]
                copy[p] = flags.max(3).mean(2)
            for p, stats in table["estimates"].items():
                pos, _, neg = p.partition("-")
                y = score[pos] - (score[neg] if neg else 0.)
                exact = copy[pos] - (copy[neg] if neg else 0.)
                for pop, use in masks.items():
                    item = stats[pop]
                    audit.close(item["accuracy"]["mean"], y[:, use].mean()*100)
                    audit.close(item["copy"]["mean"], exact[:, use].mean()*100)
                    if p == "equal-base" and pop in ("all", "neither", "usable"):
                        audit.check(item["accuracy"], y[:, use], groups[use], 1239)
                # Contributions have the full denominator. For levels, subtract the chance baseline.
                centered = y if neg else y-k/2
                pieces = np.array([(centered*(k == j)).mean(1) for j in range(3)])
                audit.close(pieces.sum(0), centered.mean(1))
                for j, term in enumerate(("rescue", "single_gain", "spoiled")):
                    a = stats["all"][term]
                    values = pieces[j]*(1 if j < 2 else -1)
                    audit.close(a["by_seed"], values*100)
                    audit.close(a["mean"], values.mean()*100)
            audit.draws.cache_clear()


def keyword(cards, audit):
    data = cards["case"]
    assert data["views"] == ["oq", "qo"]
    for model in audit.PAIR:
        histories, students = {}, {}
        for row in audit.runs(data):
            if model != row["model"]:
                continue
            m, s, role = row["args"]
            seed = row["seed"]
            assert seed == 119300+int(s) and role in ("first", "last") and m == model
            tr = row["inputs"]
            check = tr["verified"]
            assert check["changed_targets"] == 4*703 and check["location"] == 0
            assert check["retained"] == {"o37": 167564, "qwen3": 169584}[m]
            assert tr["tie_choices"] == ([2812, 0] if role == "first" else [0, 2812])
            identical = (tr["fixed"], check, row["padded"], row["weights"]["before"])
            assert histories.setdefault(seed, identical) == identical
            assert (role, seed) not in students
            students[role, seed] = row
        seeds = sorted(histories)
        assert seeds and len(students) == len(seeds)*2
        for env, panel in data["panels"].items():
            block = data["results"][env+"/"+model]
            assert block["seeds"] == seeds
            groups = np.asarray(panel["groups"])
            sql = env in audit.SQL
            gold = np.asarray(panel["correct"], int)
            sign = gold[:, 0]-gold[:, 1]
            assert np.isin(sign, (-1, 1)).all() and len(sign) == audit.NC[env]
            def stack(role, view, spelling=False):
                def get(s):
                    row = students[role, s]
                    if not spelling:
                        return row["outcomes"][env][view]
                    case = row["score"][env+"_oq"]["case"]
                    assert case["spec"] == panel["case"]
                    return case["outcomes"][view]
                return np.stack([get(s) for s in seeds])
            first, last = [stack(role, "oq")-stack(role, "qo") for role in ("first", "last")]
            effect = (first-last)*sign[None, :, None]/2
            audit.check(block["conflict"]["effect"]["D"], effect[:, :, 0 if sql else 9], groups, 1230)
            audit.check(block["conflict"]["effect"]["strict"], effect[:, :, 4], groups, 1230)
            if sql:
                assert all(panel["case"]["same"]) and panel["case"]["selected"] == panel["indices"]
                assert panel["indices"] == cards["plan"]["data"][env]["selected"]
                keep = np.asarray(panel["valid"], bool)
                audit.check(block["executable"]["effect"]["D"], effect[:, keep, 0], groups[keep], 1230)
                a, b, c, d = [stack(role, view, True) for role in ("first", "last")
                              for view in ("upper", "lower")]
                check = block["case"]["effect"]
                audit.check(check["D"], (a-b-c+d)[..., 0]/2, groups, 1230)
                exact = (a[..., 2]*b[..., 3]+c[..., 3]*d[..., 2])/2
                audit.check(check["exact_priority"], exact, groups, 1230)


def verify(cards, audit):
    for family in ("sql", "math"):
        partitions(cards, audit, family)
    keyword(cards, audit)


def tables(cards, writer):
    recovery, compare, tests = [], [], []
    for env, label in {**writer.SQL, **writer.MATH}.items():
        key = "sqlrescue" if env in writer.SQL else "mathrescue"
        for model in writer.PAIR:
            name = env+"/"+model
            base = [label, writer.MODEL[model]]
            data = cards[key]["results"][name]
            count, stats = data["counts"], data["estimates"]
            f = writer.value
            main = stats["equal-base"]
            recovery.append([*base, count["neither"]["n"],
                             *[f(stats[p]["neither"]["accuracy"]["mean"], 2)
                               for p in ("base", "first", "last", "equal")],
                             writer.with_ci(main["neither"]["accuracy"]),
                             count["usable"]["n"], writer.with_ci(main["usable"]["accuracy"])])
            v = main["all"]
            compare.append([*base,
                            *[f(stats[p]["all"]["copy"]["mean"]) for p in ("base", "equal")],
                            *[f(stats[p]["all"]["accuracy"]["mean"], 2) for p in ("base", "equal")],
                            writer.with_ci(v["accuracy"]), *[f(v[term]["mean"]*sgn, 2, True) for term, sgn in
                            (("rescue", 1), ("single_gain", 1), ("spoiled", -1))]])
            test = cards["case"]["results"][name]
            case = test.get("case", {}).get("effect")
            checks = [f(case[k]["mean"], 2) for k in ("D", "exact_priority")] if case else ["--", "--"]
            content = test["conflict"]["effect"]
            tests.append([*base, writer.NC[env], *checks, writer.with_ci(content["D"]),
                          writer.with_ci(content["strict"]),
                          writer.point(test["executable"]["effect"]["D"]) if case else "--"])
    writer.tex("recovery", recovery)
    writer.tex("parts", compare)
    writer.tex("keyword", tests)
