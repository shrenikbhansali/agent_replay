"""Separate display-dependent responses from what remains after averaging the displays."""

import argparse
import json

import numpy as np

from tiebench import load_json, save_json, sha256_file, hx
from tiebench import symmetry as sm
from . import ROOT, REPORT
from . import report_display as visible


PLAN = "b35b1606a89c16925a34d6e2c344b106ee7fc3fff000a4557e2102c00cad9fb5"
READERS = ("qwen3", "o37")
OUT = REPORT / "symmetry"
DRAWS = 10000
RUNS = ("visible", "writers", "index", "archive", "external", *READERS)


def dataset():
    assert (
        sha256_file(visible.__file__)
        == "599458a374d4583a0d11d0b9c97f85ba6a6868df42bf3cfa1e880bfefbfdf501"
    )
    panels = {}
    for scale, key, r in visible.read():
        i, j = [r[k].transpose(0, 2, 1) for k in ("first", "last")]
        ids = np.arange(i.shape[-1])
        panels[scale + "/" + key] = dict(
            decision=sm.contrast(sm.signed(i), sm.signed(j), ids, DRAWS),
            centered=sm.contrast(sm.signed(i.mean(1)), sm.signed(j.mean(1)), ids, DRAWS),
            score=sm.contrast(i, j, ids, DRAWS),
        )
    return panels, dict(bank=visible.DATA, reader=sha256_file(visible.__file__))


def writers():
    from . import overrides as ov

    assert (
        sha256_file(ov.__file__) == "093ea188afc6a207858aa54493850515d341da2ca8057bc488cda7cbde57e711"
    )
    panels = {}
    links = dict(helper=sha256_file(ov.__file__))
    for t in ("bird", "lcb", "tab"):
        for reader in READERS:
            other = ("logged", "redraw") if t == "lcb" else ()
            info, grade, group, runs, _ = ov.evidence(t, reader, other)
            prev = load_json(REPORT / "overrides" / (t + "_" + reader + ".json"))
            assert info["seeds"] == prev["seeds"]
            assert all(info["inputs"]["scores"][k] == v for k, v in prev["inputs"]["scores"].items())
            links[t + "/" + reader] = info
            checks = [("first", "last")]
            if t == "lcb":
                checks.append(other)
            if t == "tab":
                checks.extend([ov.TAB[:2], ov.TAB[2:]])
            for left, right in checks:
                x, y = runs[left], runs[right]
                assert x["unaided"].shape == y["unaided"].shape == (3, len(group))
                key = "/".join((t, reader, left, right))
                panels[key + "/solo"] = dict(
                    success=sm.contrast(x["unaided"], y["unaided"], group, DRAWS)
                )
                for line, (a, b) in grade.items():
                    ix = a != b
                    xo, yo = [sm.orient(z[line][..., ix], b[ix]) for z in (x, y)]
                    panels[key + "/" + line] = dict(
                        success=sm.contrast(x[line], y[line], group, DRAWS),
                        conflicts=sm.contrast(xo, yo, group[ix], DRAWS),
                    )
    return panels, links


def index():
    from . import report_pair as rp

    links = dict(helper=sha256_file(rp.__file__))
    panels = {}
    for t in ("bird", "lcb", "tab"):
        for reader in READERS:
            source = REPORT / "pair/pilot" / f"{t}_{reader}_3s.json"
            if t == "tab" and not source.is_file():
                continue
            prior = load_json(source)
            assert len(prior["seeds"]) == 3
            key = t + "/" + reader
            links[key] = sha256_file(source)
            arms = ("A", "B")
            data = [rp.read("pilot", t, reader, j, arms) for j in prior["seeds"]]
            for z, j in zip(data, prior["seeds"], strict=True):
                assert z[5] == {k: prior["inputs"][str(j)][k] for k in arms}
            p = data[0][3]
            a, b, c = data[0][6]
            for v, name in enumerate((a, b)):
                ix = p.ok[name] != p.ok[c]

                def outcomes(arm):
                    pick = np.stack([z[1][arm][v] for z in data])
                    good = np.stack([z[0][arm][v] for z in data])
                    choose = pick == np.arange(2)[None, :, None, None]
                    np.testing.assert_array_equal(good, np.where(choose, p.ok[name], p.ok[c]))
                    return dict(designated=choose, conflicts=sm.orient(good[..., ix], p.ok[c][ix]))

                s, r = map(outcomes, arms)
                groups = np.asarray(p.cluster)
                section = {}
                for what, x in s.items():
                    use = groups if what == "designated" else groups[ix]
                    y = r[what]
                    section[what] = sm.contrast(x, y, use, DRAWS)
                    for fmt in range(2):
                        section[what + str(fmt)] = sm.contrast(x[:, :, fmt], y[:, :, fmt], use, DRAWS)
                panels[key + ("/upg" if v else "/orig")] = section
    return panels, links


def implicit(mode, random=False):
    from . import counterfactual_score as cf

    assert (
        sha256_file(cf.__file__) == "2b49f921b287ac7d4dcd8696022e44d098898be4e9628a851cc68e903c9f0987"
    )
    z = cf.fixed()
    if mode == "archive":
        bank, links = cf.archive(3)
    elif mode == "external":
        bank, links = cf.external(3, random)
    else:
        bank, links = cf.natural(mode, 3)
    use = "natural_0" if mode in READERS else "archive"
    links = dict(proof=links, helper=sha256_file(cf.__file__), forecast=cf.graph.LOCKED)
    panels = {}
    for test, (rows, scores, clip) in bank.items():
        ix, pairs, groups, _, _ = cf.metrics.comparison("h4", z["roster"], rows)
        delta = cf.k.offset(z["vectors"][use]["linear"], pairs)
        rules = [
            ("contrast", "released", "reversed"),
            ("first", "released", "tie_aware"),
            ("last", "reversed", "tie_aware"),
        ]
        if "random" in scores:
            rules.append(("random", "random", "tie_aware"))
        orient = np.where(pairs[:, 0] < pairs[:, 1], 1, -1)
        for name, a, b in rules:
            for amount in [0.0, 0.5, 1.0] if name != "random" else [0.0]:

                def get(arm):
                    raw = scores[arm][:, ix]
                    if arm in ("released", "reversed"):
                        raw = cf.k.shift(raw, amount * delta, arm)
                    return raw * orient

                x, y = get(a), get(b)
                panels[f"{test}/{name}/{amount}"] = dict(
                    decision=sm.contrast(sm.signed(x), sm.signed(y), groups, DRAWS),
                    score=sm.contrast(x, y, groups, DRAWS),
                )
    return panels, links


def report(mode, check=False, random=False):
    assert sha256_file(ROOT / "prereg/v4_replicated_effect.md") == PLAN
    assert not random or mode == "external"
    if mode in ("visible", "writers", "index"):
        panels, links = {"visible": dataset, "writers": writers, "index": index}[mode]()
    else:
        panels, links = implicit(mode, random)
    for key, w in panels.items():
        view = w.get("decision", w.get("designated", w.get("conflicts", w.get("success"))))
        z = view["statistics"]
        print(
            key,
            " ".join(f"{k}={a['effect']:.4f}" for k, a in z.items()),
            "same=%.4f" % z["total"]["observed"],
        )
    out = dict(
        panels=panels,
        mode=mode,
        sources=json.loads(json.dumps(links)),  # archived proofs can use integer seed keys
        plan=PLAN,
        helper=sha256_file(sm.__file__),
        implementation=sha256_file(__file__),
        fingerprint=hx(panels),
    )
    file = OUT / (mode + ("_random" if random else "") + ".json")
    if file.exists() or check:
        assert out == load_json(file)
    else:
        save_json(file, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=RUNS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--random", action="store_true")
    report(**vars(p.parse_args()))
