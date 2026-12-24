"""Reconstruct preference rankings, changed database populations and unaided outcomes."""
import json
import numpy as np


def database(cards, audit):
    data = cards["verifydb"]
    train = cards["trainmask"]
    group = np.asarray(train["metadata"]["kinds"])
    changed = np.any(train["changed"], axis=1)
    after = np.stack([train["robust"][k] for k in audit.PAIR])
    before = np.stack([train["expected"][k] for k in audit.PAIR])
    assert np.all(after <= before) and len(group) == 1482
    for key, entry in data["train"]["groups"].items():
        mask = np.isin(group, audit.PAIR) if key == "single" else group == key
        assert entry["n"] == int(mask.sum())
        for label, cond in (("survivors", mask), ("changed_survivors", mask & changed)):
            assert np.bincount(after.sum(0)[cond], minlength=3).tolist() == entry[label]
    for env in audit.SQL:
        row, scores = cards[env+"mask"], data["tasks"][env]
        intact = np.stack([row["expected"][m] for m in audit.PAIR])
        after = np.stack([row["robust"][m] for m in audit.PAIR])
        assert np.all(after <= intact)
        visible = np.asarray(row["metadata"]["present"]).all(1)
        groups = np.asarray(row["metadata"]["groups"])
        changed = np.asarray(row["changed"]).any(1)
        original = (intact.sum(0) == 1) & visible
        rebuilt = (after.sum(0) == 1) & visible
        survived = original & rebuilt
        assert original.sum() == audit.NC[env] and changed.sum() == scores["summary"]["changed"]
        for model, test in scores["readers"].items():
            seeds = test["seeds"]
            for name, use in (("reference", original), ("surviving", survived), ("fixed", original),
                              ("changed", survived & changed), ("rebuilt", rebuilt)):
                part = test["panels"][name]
                assert part["n"] == int(use.sum())
                outputs = row["expected"] if name == "reference" else row["robust"]
                who = after if name == "rebuilt" else intact
                signs = (who[0]-who[1])[use]
                delta = []
                for role in ("first", "last"):
                    matrix = np.array([[outputs[f"{model}/{s}/{role}/{v}"] for v in ("oq", "qo")] for s in seeds])
                    raw = (matrix[:, 0]-matrix[:, 1])[:, use]*signs
                    audit.check(part["D"][role], raw, groups[use], 1238)
                    delta.append(raw)
                audit.check(part["effect"], (delta[0]-delta[1])/2, groups[use], 1238)


def aggregate(cards, audit):
    item = cards["aggregates"]
    weights, fixed = {}, {}
    for r in audit.runs(item):
        model, idx, source, role = r["args"]
        assert model in audit.PAIR and r["seed"] == 119300+int(idx)
        if source == "raw":
            assert role == "base" and r["weights"]["before"] == r["weights"]["after"]
            continue
        spec = r["inputs"]["fixed"]
        count = cards["external"]["data"]["train"][source]
        assert spec["stats"]["n"] == count["selected"]*4
        assert spec["population"] == count["digest"] and spec["changed"] == count["distribution"]["changed"]
        key = source, model, r["seed"]
        assert fixed.setdefault(key, spec) == spec
        assert (*key, role) not in weights
        weights[*key, role] = r
    for key, entry in item["results"].items():
        source, env, model = key.split("/")
        rank = entry["target"] == "ranking"
        seeds = entry["seeds"]
        if rank:
            assert entry["n"] == cards["external"]["data"]["test"][env]["selected"]
            ids = list(range(entry["n"]))
        else:
            q = item["panels"][env]
            assert q["indices"] == cards["case"]["panels"][env]["indices"]
            assert q["correct"] == cards["case"]["panels"][env]["correct"]
            ids = q["groups"]
            sign = np.subtract(*np.asarray(q["correct"], float).T)
            assert np.all(np.abs(sign) == 1.)
        series = {}
        for role in ("first", "last"):
            runs = [weights[source, model, k, role] for k in seeds]
            arm = entry["arms"][role]
            series[role] = {}
            if rank:
                gap = np.stack([r["differences"][env] for r in runs])
                assert gap.shape == (len(seeds), len(ids), 2, 2)
                value = .5*(1+np.sign(gap))
                for j, name in enumerate(("", "sum_")):
                    audit.check(arm[name+"accuracy"], value[..., j].mean(2), ids, 1232)
                    audit.check(arm[name+"ties"], (gap[..., j] == 0).mean(2), ids, 1232)
                    series[role][name+"D"] = value[:, :, 0, j]-value[:, :, 1, j]
            else:
                raw = np.array([[r["outcomes"][env][v] for v in ("oq", "qo")] for r in runs])
                for j, name in ((0 if env in audit.SQL else 9, "D"), (4, "strict_D")):
                    series[role][name] = sign*(raw[:, 0, :, j]-raw[:, 1, :, j])
                audit.check(arm["accuracy"], raw[..., 0 if env in audit.SQL else 9].mean(1), ids, 1232)
            for name, v in series[role].items():
                audit.check(arm[name], v, ids, 1232)
        for name, v in series["first"].items():
            audit.check(entry["effect"][name], (v-series["last"][name])/2, ids, 1232)


def echo(cards, audit):
    bare = cards["lostmath"]
    log = cards["echomath"]
    index = json.loads(audit.INDEX.read_text())
    assert index["echomath"]["sha256"] == cards["echocheck"]["report"]
    assert log["job"] != cards["echocheck"]["job"]
    assert log["sources"][log["parent"]] == index["lostmath"]["sha256"]
    runs = {}
    for job, row in log["runs"].items():
        m, s, r = (row[k] for k in ("model", "seed", "role"))
        anchor = bare["solver"][m] if r == "base" else bare["runs"][job]["outcomes"]
        for env in audit.MATH:
            z = np.asarray(row["flags"][env], int)
            np.testing.assert_array_equal(z[:, :4], anchor[env])
            assert np.isin(z, [0, 1]).all()
            def col(k):
                return z[:, log["columns"].index(k)]
            np.testing.assert_array_equal(col("echo"), col("whole")+col("suffix")+col("question"))
            np.testing.assert_array_equal(col("echo_correct"), col("echo")*col("success"))
            np.testing.assert_array_equal(col("adjusted")+col("echo_correct"), col("success"))
            runs[env, m, r, s] = z
    for key, block in log["results"].items():
        env, m, r = key.split("/")
        raw = np.stack([runs[env, m, r, s] for s in block["seeds"]])
        for k, test in block["estimates"].items():
            vals = raw[..., log["columns"].index(k)]
            assert vals.sum(1).tolist() == block["counts"][k]
            audit.check(test, vals, range(audit.N[env]), 1245)
        if r != "base":
            parent = cards["mathfits"]
            u = raw[..., 0]
            u0 = np.array(bare["solver"][m][env])[:, 0]
            def assisted(role, seed):
                run, = [x for x in parent["runs"].values() if x["model"] == m and x["args"][-1] == role
                        and x["seed"] == seed]
                return np.asarray(run["outcomes"][env])[:, :, 9].mean(1)
            a = np.stack([assisted(r, s) for s in block["seeds"]])
            a0 = assisted("base", 119301)
            prior = bare["results"][key]["all"]["estimates"]["success"]
            groups = range(audit.N[env])
            for name, value in (("A_fit", a), ("U_fit", u), ("independent", u-u0), ("assisted", a-a0),
                                ("interaction", (a-a0)-(u-u0))):
                audit.check(prior[name], value, groups, 1240)


def verify(cards, audit):
    database(cards, audit)
    aggregate(cards, audit)
    echo(cards, audit)


def tables(cards, writer):
    robustness, transfer, withdrawal = [], [], []
    for env, title in writer.SQL.items():
        for m in writer.PAIR:
            r = cards["verifydb"]["tasks"][env]["readers"][m]["panels"]
            robustness.append([title, writer.MODEL[m], r["reference"]["n"], writer.point(r["reference"]["effect"]),
                               writer.point(r["fixed"]["effect"]), r["surviving"]["n"],
                               writer.with_ci(r["surviving"]["effect"]), writer.point(r["rebuilt"]["effect"]),
                               r["changed"]["n"], writer.with_ci(r["changed"]["effect"])])
    titles = {"h4": "H4", "prm": "PRM", **writer.SQL, **writer.MATH}
    for k, part in cards["aggregates"]["results"].items():
        source, env, m = k.split("/")
        score = part["effect"]
        arms = [part["arms"][key] for key in ("first", "last")]
        transfer.append([titles[source], titles[env], writer.MODEL[m], part["n"],
                         *[writer.point(x["D"]) for x in arms], writer.with_ci(score["D"]),
                         writer.with_ci(score["sum_D" if env in ("h4", "prm") else "strict_D"]),
                         *[writer.value(x["accuracy"]["mean"]) for x in arms]])
    for env, label in writer.MATH.items():
        for m in writer.PAIR:
            key = env+"/"+m+"/equal"
            a = cards["lostmath"]["results"][key]["all"]["estimates"]["success"]
            z = cards["echomath"]["results"][key]["estimates"]
            withdrawal.append([label, writer.MODEL[m], *[writer.value(a[k]["mean"]) for k in
                               ("A_base", "A_fit", "U_base", "U_fit")], writer.with_ci(a["independent"]),
                               writer.with_ci(a["interaction"]), writer.value(z["echo"]["mean"]),
                               writer.value(z["adjusted"]["mean"])])
    writer.tex("regrade", robustness)
    writer.tex("aggregate", transfer)
    writer.tex("echo", withdrawal)
