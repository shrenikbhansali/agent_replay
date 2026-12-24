"""Certified transfer of source and position effects to forced choice in three benchmarks."""
from collections import defaultdict
import base64
import json
import os
from pathlib import Path
import sys
import zlib

import numpy as np

import decide1224 as w
from decide1224 import N, OUT, ROOT, MODELS, tasks, c, v, t, math, sha, load, freeze, hx

SEEDS = (119301, 119302, 119303)
INCLUDE = (0, 1, 2, 3, 4, 9)
RANDOM = 1224
BINARY = [w.FIELDS[j] for j in INCLUDE]
GOLD = w.FIELDS.index("p_correct")


def compress(y):
    # One byte of binary indicators + four bytes of normalized probability per presentation.
    # No prompts, responses, source identifiers, logits or answer keys.
    flags = y[:, :, INCLUDE]
    assert np.all((flags == 0) | (flags == 1))
    bits = np.packbits(flags.astype("u1"), axis=2, bitorder="little")
    p = y[:, :, GOLD]
    assert np.all((p >= 0) & (p <= 1))
    values = np.rint(10**7*p).astype("<u4")
    entry = base64.b64encode(zlib.compress(bits.tobytes()+values.tobytes(), level=6)).decode()
    recovered = expand(entry, y.shape[:2])
    assert np.array_equal(recovered[:, :, :-1], flags)
    np.testing.assert_allclose(recovered[:, :, -1], p, atol=1e-9, rtol=0)
    return entry


def expand(entry, shape):
    raw = zlib.decompress(base64.b64decode(entry))
    size = int(np.prod(shape))
    assert len(raw) == 5*size
    z = np.frombuffer(raw[:size], "u1").reshape(*shape, 1)
    probability = np.frombuffer(raw[size:], "<u4").reshape(*shape, 1)/10**7
    flags = np.unpackbits(z, axis=2, count=len(INCLUDE), bitorder="little")
    return np.concatenate((flags, probability), axis=2)


def training_anchors(tags):
    result = {}
    for family, worker, name in (("source", v, "choose1217"), ("sql", t, "ties1219"), ("math", math, "fit1220")):
        for task in tasks(tags, name):
            if family == "source":
                _, model, seed, role = worker.parse(task["args"])
            else:
                model, seed, role = worker.parse(task["args"])
            if role == "base":
                continue
            old, meta, _ = worker.verified(task)
            key = model, seed, family, role
            lock = dict(state=old["state"], training=old["training"], bill=old["digests"]["bill.json"])
            assert result.setdefault(key, [lock, []])[0] == lock
            result[key][1].append({k: meta[k] for k in ("tag", "job", "check", "verifier")})
    return result


def grouping(texts):
    names = {}
    return [names.setdefault(item, len(names)) for item in texts]


def membership(w=w):
    labels = c.keys()
    sets, index, proposals = c.questions(), c.record()["details"], w.bank()
    solvers = load(w.PROOF)
    data = {}
    for env, count in N.items():
        records = index["data"][env]
        p = np.array([proposals[env][m] for m in MODELS]).T
        assert p.shape == (count, 2)
        win = (p == np.array(labels[env])[:, None]).astype(int)
        mask = (win.sum(1) == 1) & (p.min(1) >= 0)
        q = solvers["population"][env]
        assert hx(mask.nonzero()[0].tolist()) == q["selected"]
        assert mask.sum() == q["total"] and win[mask].sum(0).tolist() == q["right"]
        groups = grouping(c.normalize(row["question"]) for row in sets[env])
        assert len(set(groups)) == records["distinct_questions"]
        data[env] = dict(n=count, correct=win.tolist(), present=(p >= 0).astype(int).tolist(),
                         same=(p[:, 0] == p[:, 1]).astype(int).tolist(), conflict=q["total"],
                         groups=groups, subject=records["group"], references=records["references"],
                         duplicates=[int(len(set(z["options"])) != len(z["options"])) for z in sets[env]])
    return data, solvers


def collect(tags, w=w, worker_name="decide1224"):
    panels, drafts = membership(w)
    anchors = training_anchors(tags)
    grid = defaultdict(dict)
    fixed, runs = {}, {}
    used = set()
    for task in tasks(tags, worker_name):
        info, meta, scores = w.verified(task)
        model, seed, family, role = ident = w.parse(task["args"])
        assert role != "draft" and ident not in used
        used.add(ident)
        def same(key, obj):
            assert fixed.setdefault((model, key), obj) == obj
        same("hardware", info["device"])
        same((seed, "before"), info["state"]["before"])
        old = drafts["details"][model]
        if seed == SEEDS[0]:
            assert old["weights"]["before"] == info["state"]["before"]
        if family != "reference":
            anchor, links = anchors[ident]
            assert info["training"] == anchor["training"] and info["state"] == anchor["state"]
            assert info["digests"]["bill.json"] == anchor["bill"]
            padded = load(w.OUT/task["job"]/"bill.json")["padded"]
        else:
            assert info["training"] is None and info["state"]["before"] == info["state"]["after"]
            links, padded = [], 0
        released, diagnostics = {}, {}
        labels = w.visible(family, role)
        for env, panel in panels.items():
            raw = scores[env]
            y = np.stack([raw[n] for n in labels], axis=1)
            assert y.shape == (N[env], len(labels), len(w.FIELDS))
            correct = np.array(panel["correct"])[:, None]
            ifmatched = y[:, :, 1:3]
            assert np.all(correct*ifmatched <= y[:, :, 0, None])
            assert np.all((1-correct)*ifmatched <= 1-y[:, :, 0, None])
            assert np.all(y[:, :, 9]*y[:, :, 0] == 0)
            for j, name in enumerate(labels):
                metric = info["metrics"][env+"_"+name]
                for key in ("inputs", "sizes", "covered"):
                    same((env, name, key), metric[key])
                assert metric["n"] == len(y)
                assert metric["ties"] == y[:, j, 4].sum() and metric["top"] == y[:, j, 3].sum()
                assert metric["lost"] == y[:, j, 9].sum()
            released[env] = compress(y)
            diagnostics[env] = dict(margin=float(y[:, :, 5].mean()),
                                    tie=float(y[:, :, 4].mean()), proper=float(y[:, :, 3].mean()),
                                    absent=int(y[:, :, 9].sum()))
            grid[env, model, family, role][seed] = y
        runs[task["job"]] = dict(meta, repeated=links, padded=padded, views=labels, outcomes=released,
                                 diagnostics=diagnostics, population=info["population"])
        print("paired", task["job"], ident, len(links), flush=True)
    assert used
    return panels, drafts, grid, runs


def bounds(metric, groups, rep=10000):
    """Resample paired seeds and clusters in small blocks, including large problem-level panels."""
    if not metric:
        return {}
    names = list(metric)
    data = np.stack([np.asarray(metric[k], float) for k in names], axis=0)
    f, seeds, n = data.shape
    assert len(groups) == n and np.isfinite(data).all()
    out = {k: dict(mean=float(100*y.mean()), by_seed=(100*y.mean(1)).tolist())
           for k, y in zip(names, data, strict=True)}
    g, idx = np.unique(groups, return_inverse=True)
    if len(g) <= 1:
        for v0 in out.values():
            v0.update(interval=None, fixed_seeds=None)
        return out
    agg = np.stack([np.bincount(idx, weights=v0, minlength=len(g)) for v0 in data.reshape(-1, n)])
    sizes = np.bincount(idx)
    # Independent generators avoid allocating a dense matrix of all pairs of questions.
    rng, ini = [np.random.default_rng(z) for z in np.random.SeedSequence(RANDOM).spawn(2)]
    a = np.full(len(g), 1/len(g))
    b = np.full(seeds, 1/seeds)
    draws = np.zeros((2, rep, f))
    for j in range(0, rep, 256):
        h = min(rep-j, 256)
        weights = rng.multinomial(len(g), a, size=h)
        sample = weights.astype(float) @ agg.T
        sample = sample.reshape(h, f, seeds)/(weights @ sizes)[:, None, None]
        freq = ini.multinomial(seeds, b, size=h)
        draws[0, j:j+h] = (sample*freq[:, None]).sum(2)/seeds
        draws[1, j:j+h] = sample.mean(2)
    lo, hi = np.percentile(draws*100, [2.5, 97.5], axis=1)
    for k, label in enumerate(names):
        out[label].update(interval=[float(lo[0, k]), float(hi[0, k])],
                          fixed_seeds=[float(lo[1, k]), float(hi[1, k])])
    return out


def metrics(x, family, names, sign):
    # Positive sign when the OLMo choice is correct. Orient the raw contrasts by A or first.
    if family == "source":
        o = x[:, :, [names.index(k) for k in ("oqA", "qoA")]]
        q = x[:, :, [names.index(k) for k in ("oqB", "qoB")]]
    else:
        o = x[:, :, [names.index("oq")]]
        q = x[:, :, [names.index("qo")]]
    sd = sign[None, :, None]
    a, b = o[:, :, :, 0], q[:, :, :, 0]
    def avg(z):
        return z.mean(axis=2)
    third = 1-np.maximum(o[:, :, :, 1], o[:, :, :, 2])-o[:, :, :, 9]
    other = 1-np.maximum(q[:, :, :, 1], q[:, :, :, 2])-q[:, :, :, 9]
    assert min(third.min(), other.min()) >= 0
    return dict(o=avg(a), q=avg(b), success=avg((a+b)/2), switch=avg(np.abs(a-b)),
        D=avg((a-b)*sd), probability=avg((o[:, :, :, GOLD]-q[:, :, :, GOLD])*sd),
        good=avg(np.where(sd == 1, a, b)), bad=avg(np.where(sd == 1, b, a)),
        obey=avg(o[:, :, :, 1]*q[:, :, :, 2]), invert=avg(o[:, :, :, 2]*q[:, :, :, 1]),
        third=avg((third+other)/2), compliant=avg((o[:, :, :, 3]+q[:, :, :, 3])/2),
        tie=avg((o[:, :, :, 4]+q[:, :, :, 4])/2))


def contrast(a, b):
    out = {k: (a[k]-b[k])/2 for k in ("D", "probability")}
    for k, j in (("good", "bad"), ("bad", "good"), ("obey", "invert"), ("invert", "obey")):
        out[k] = (a[k]+b[j])/2
    for k in ("success", "switch", "third", "compliant", "tie"):
        out[k] = (a[k]+b[k])/2
    out["o_favored"] = (a["o"]+b["q"])/2
    out["q_favored"] = (a["q"]+b["o"])/2
    return out


def point(z):
    return {k: dict(mean=float(100*x.mean()), by_seed=(100*x.mean(axis=1)).tolist())
            for k, x in z.items()}


def analyze(panels, grid, rep=10000):
    results = {}
    passed = {family: {} for family in ("source", "sql", "math")}
    for env, model in sorted({k[:2] for k in grid}):
        panel = panels[env]
        win = np.asarray(panel["correct"])
        sign = win[:, 0]-win[:, 1]
        valid = np.asarray(panel["present"]).min(1) == 1
        use = (sign != 0) & valid
        wrong = (win.sum(1) == 0) & valid
        labels = np.arange(len(use))
        assert sum(use) == panel["conflict"] and sum(use) > 0
        for family, policies in w.ARMS.items():
            if family == "reference":
                continue
            arms, seeds, levels = {}, {}, {}
            for role in (*policies, "base"):
                kind = "reference" if role == "base" else family
                trials = grid.get((env, model, kind, role), {})
                if not trials:
                    continue
                names = w.visible(kind, role)
                seeds[role] = sorted(trials)
                x = np.stack([trials[k] for k in seeds[role]])
                values = metrics(x, family, names, sign)
                levels[role] = values
                full = {k: values[k] for k in ("o", "q", "success", "switch", "compliant", "tie")}
                arms[role] = dict(all=point(full), conflict=point({k: z[:, use] for k, z in values.items()}),
                                  wrong=point({k: values[k][:, wrong] for k in ("success", "third")}) if wrong.any() else {})
            left, right = policies[:2]
            if not (left in levels and right in levels):
                continue
            assert seeds[left] == seeds[right]
            effect = contrast(levels[left], levels[right])
            assert np.allclose((effect["good"]-effect["bad"])[:, use], effect["D"][:, use])
            tests = {"conflict": (use, labels), "no_letters": (use & ~np.asarray(panel["references"], bool), labels),
                     "o_correct": (use & (sign == 1), labels), "q_correct": (use & (sign == -1), labels),
                     "same_text": (use, np.array(panel["groups"])),
                     "distinct_options": (use & ~np.asarray(panel["duplicates"], bool), labels)}
            if env == "pro":
                tests["subjects"] = use, np.array(panel["subject"])
            for extra in ("neither_AB", "same_proposals"):
                if extra in panel:
                    tests[extra] = use & np.asarray(panel[extra], bool), labels
            estimates = {}
            for key, (mask, grp) in tests.items():
                chosen = {k: z[:, mask] for k, z in effect.items()
                          if key == "conflict" or k in ("D", "probability")}
                if key == "conflict":
                    for label in levels:
                        if seeds[label] == seeds[left]:
                            chosen[label] = levels[label]["D"][:, mask]
                estimates[key] = dict(n=int(mask.sum()), groups=len(set(grp[mask])),
                                      stats=bounds(chosen, grp[mask], rep) if mask.any() else {})
            whole = {k: effect[k] for k in ("success", "switch", "o_favored", "q_favored")}
            whole["q_minus_o"] = whole["q_favored"]-whole["o_favored"]
            # Whole-population values are descriptive fixed mappings, without choosing a winner per question.
            results[env+"/"+model+"/"+family] = dict(arms=arms, seeds=seeds, estimates=estimates, full=point(whole))
            number = estimates["conflict"]["stats"]["D"]
            if seeds[left] == list(SEEDS) and number["interval"]:
                passed[family][env+"/"+model] = number["interval"][0]
            print(env, model, family, seeds[left], number["mean"], number["interval"], flush=True)
    tests = {family: {str(k): all(v0 > k for v0 in values.values()) if len(values) == 6 else None
                      for k in (0, 10)} for family, values in passed.items()}
    return dict(results=results, thresholds=tests)


def test():
    # O and Q alternate as winner. Obey the chosen convention on every question.
    gold = [[1, 0], [0, 1]]*4
    panel = dict(groups=list(range(8)), references=[0]*7+[1], duplicates=[0]*8, correct=gold, present=[[1, 1]]*8, conflict=8)
    grid = defaultdict(dict)
    for family in ("sql", "source", "math"):
        for i, role in enumerate(w.ARMS[family][:2]):
            names = w.visible(family, role)
            y = np.zeros((8, len(names), len(w.FIELDS)))
            for j, name in enumerate(names):
                choose = (j % 2)^i
                y[:, j, 1+choose] = 1
                y[:, j, 0] = np.asarray(gold)[:, choose]
                y[:, j, GOLD] = .8*y[:, j, 0]+.1
            compress(y)
            grid["arc", MODELS[0], family, role] = {SEEDS[0]: y}
    result = analyze({"arc": panel}, grid, 1000)
    assert len(result["results"]) == 3
    for row in result["results"].values():
        obj = row["estimates"]["conflict"]["stats"]
        assert obj["D"]["mean"] == obj["obey"]["mean"] == 100
        assert np.isclose(obj["probability"]["mean"], 80)
        assert obj["third"]["mean"] == 0 and row["full"]["success"]["mean"] == 50
        assert row["estimates"]["no_letters"]["n"] == 7
    # Verify the blocked resampling with direct, repeated rows.
    y = np.array([[1, 0, 0, 1, 0], [0, 0, 1, 0, 1]])
    groups = [0, 1, 0, 2, 0]
    b = bounds({"D": y}, groups, 1000)["D"]
    ci, cj = [np.random.default_rng(z) for z in np.random.SeedSequence(1224).spawn(2)]
    draws = ci.multinomial(3, [1/3]*3, 1000)
    sd = cj.multinomial(2, [.5]*2, 1000)
    direct = [np.repeat(np.repeat(y, i, axis=0), j[groups], axis=1).mean()*100 for i, j in zip(sd, draws)]
    np.testing.assert_allclose(b["interval"], np.percentile(direct, [2.5, 97.5]))
    print("Checked all orientations, legal-choice probabilities, clustered uncertainty and public encoding.")


def report(name, tags):
    panels, drafts, grid, runs = collect(tags)
    result = analyze(panels, grid)
    if name == "all":
        assert len(result["results"]) == 18 and all(v0["0"] is not None for v0 in result["thresholds"].values())
    sources = {w.e.localpath(Path(__file__)): sha(Path(__file__))}
    for _, family, role in set(k[1:] for k in grid):
        sources.update(w.pins(family, role))
    freeze(OUT/(name+".json"), dict(**result, runs=runs, panels=panels, drafts=drafts, sources=sources,
        binary=BINARY, serialized="Base64, zlib, row major flags uint8 LSB first, then p(correct)*1e7 as uint32 LE",
        job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
