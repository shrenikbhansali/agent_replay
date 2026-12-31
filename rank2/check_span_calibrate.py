"""CPU check of the locked SQuAD calibration experiment after publication.

Reproduce all fitted action hashes with the original history helper. Separately
reconstruct the full and learned features, graded choices, paired estimands and
article intervals. The numerical ridge solver and archived banks are shared.
No access to benchmark files from the synthetic entry points.
"""
from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import stdtrit

from rank2 import span_replay as replay, veto_nq as nq


TAGS = ("ms24", "o332", "q314")
ARMS = ("q", "e", "b")
RIVALS = ("full/q", "full/b", "learned", "cheap", "window/selected", "max/e")
MAIN = ("10/full/e",) + tuple("10/full/e-"+r for r in RIVALS)
INTERACTIONS = ("delta/full/e-full/q", "delta/full/e-full/b")
SEED = 2026123213
DRAWS = 16384
TOL = 1.e-9


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def historical(y, groups):
    """Give each article the same integer mass, then rank with exact ties."""
    counts = Counter(groups)
    mass = math.lcm(*counts.values())
    units = [mass//counts[g] for g in groups]
    hit = [sum(weight for weight, grade in zip(units, column) if grade) for column in y.T]
    seq = sorted(range(10), key=lambda j: (-hit[j], j))
    scale = mass * len(counts)
    return seq, np.asarray([a/scale for a in hit]), np.asarray([v/scale for v in units])*len(y)


def lexical(rows):
    """Token windows and character offsets on official normalized text."""
    tab = np.empty((len(rows), 10, 11))
    eq = np.empty((len(rows), 10, 10), dtype=bool)
    log = math.log1p
    for i, row in enumerate(rows):
        p = replay._tokens(row.context)
        vocab = set(p)
        labels = [replay._tokens(a) for a in row.answers]
        size = len(" ".join(p))+2
        # Matches can overlap, even sharing token boundaries.
        starts = {}
        for k, token in enumerate(p):
            starts.setdefault(token, []).append(k)
        matches = {}
        for j, (z, a) in enumerate(zip(labels, row.answers, strict=True)):
            eq[i, j] = [bool(z) and z == b for b in labels]
            if z not in matches:
                matches[z] = [k for k in starts.get(z[0], ()) if p[k:k+len(z)] == z] if z else []
            at = matches[z]
            pos = sum(len(t)+1 for t in p[:at[0]])/size if at else 1.
            tab[i, j] = (bool(at), bool(z), not a.strip(), log(len(a.strip())), log(len(z)),
                         len(z) == 1, any(c.isdigit() for t in z for c in t), log(len(at)), pos,
                         sum(t in vocab for t in z)/max(1, len(z)), math.log(size))
    return tab, eq


def features(lex, eq, menu, mu):
    """Independent design matrix for NQ's 28 cheap covariates."""
    same = eq[:, menu][:, :, menu]
    x = lex[:, menu]
    s, n = x[:, :, 0], same.sum(2)
    r = np.broadcast_to(mu[menu], n.shape)
    rank = np.broadcast_to(np.arange(len(menu)), n.shape)
    p = n/len(menu)
    agreement = same * r[:, None, :]
    peak = agreement.max(2)
    columns = (n, np.log1p(n), p, same[:, :, :4].sum(2), agreement.sum(2), peak, r,
               1/(rank+1), rank == 0, rank < 4, s.mean(1, keepdims=True),
               p.max(1, keepdims=True), s*r, s*p, s*np.log1p(n), s*peak, s*(rank < 4))
    return np.concatenate([x, np.stack(np.broadcast_arrays(*columns), axis=2)], axis=2)


def verdict(x, z):
    maximum = z.max(1)[:, None]
    win = np.zeros_like(z, dtype=float)
    for col in z.T:
        win += z > col[:, None]
    u = np.tanh(z/6.)
    extra = np.stack((np.clip(z, -15., 15.), u, z > 0, u*x[:, :, 0], win/z.shape[1],
                      z == maximum, np.tanh((z-maximum)/6.)), axis=-1)
    return np.concatenate((x, extra), axis=2)


def train(x, y, weight):
    """Reuse the locked numerical solver. Check its scaling and score equations."""
    f = nq.logistic(x, y, weight, ridge=4.)
    n, k, d = x.shape
    w = np.repeat(weight/k, k)
    a = x.reshape(n*k, d)
    mu = np.average(a, axis=0, weights=w)
    sd = np.maximum(.1, np.average((a-mu)**2, axis=0, weights=w)**.5)
    check(np.allclose(f.center, mu, rtol=1e-10, atol=1e-10)
          and np.allclose(f.scale, sd, rtol=1e-10, atol=1e-10), "scaler")
    z = np.c_[np.ones(len(a)), ((a-f.center)/f.scale).clip(-5., 5.)]
    penalty = np.r_[.2, np.repeat(4., d)]
    prob = 1/(1+np.exp(np.clip(-z@f.beta, -35., 35.)))
    gradient = z.T @ (w*(prob-y.ravel())) + penalty*f.beta
    hessian = z.T @ ((w*prob*(1-prob))[:, None]*z) + np.diag(penalty)
    check(gradient @ np.linalg.solve(hessian, gradient) < 1.01e-9, "ridge fit convergence")
    return f


def intent(panel, history_em, acts, fit, tags=TAGS):
    """Recover full and cheap learned choices from history and masked inputs."""
    h = panel.history
    check(not set(panel.groups[h]) & set(panel.groups[~h]), "shared article")
    seq, mu, weights = historical(history_em, panel.groups[h])
    check(seq == fit["order"] and [round(x, 10) for x in mu.tolist()] == fit["history_em"],
          "historical order")
    lex, eq = lexical(panel.rows)
    check(np.array_equal(lex[:, :, 0].all(1), panel.full), "membership subset")
    check(np.array_equal(lex[:, :, 0], [r.supported for r in panel.rows]), "membership feature")
    models = {}
    verified = 0
    for k in (10, 4):
        menu = np.asarray(seq[:k])
        x = features(lex, eq, menu, mu)
        check(x.shape == (len(h), k, 28), "wrong cheap features")
        def validate(label, actual):
            nonlocal verified
            check(np.array_equal(acts[k][label], actual), f"action mismatch {k}/{label}")
            verified += 1
        def model(label, predictors):
            if k == 10:
                models[label] = train(predictors[h], history_em[:, menu], weights)
            prob = models[label](predictors[~h])
            validate(label, menu[prob.argmax(1)])
            validate("core/"+label, menu[prob[:, :4].argmax(1)])
        model("learned", x)
        for tag in tags:
            for arm in ARMS:
                key = arm+"/"+tag
                score = panel.scores[tag][arm][:, menu]
                model("full/"+key, verdict(x, score))
                validate("max/"+key, menu[score[~h].argmax(1)])
        choice = "nq_plurality" if fit["cheap"] == "plurality" else fit["cheap"]
        validate("cheap", acts[k][choice])
    return verified

def quantities(y, acts, tags=TAGS):
    """Pair initial and enlarged choices within each question and each judge."""
    levels = {}
    obs = {}
    for k in (4, 10):
        def select(label):
            labels = [label] if label in acts[k] else [label+"/"+tag for tag in tags]
            ids = np.column_stack([acts[k][s] for s in labels])
            return np.take_along_axis(y, ids, axis=1).mean(1)
        levels[k] = {a: select(a) for a in ("full/e", *RIVALS)}
        if k == 10:
            core = {a: select("core/"+a) for a in ("full/e", "full/q", "full/b")}
    levels["delta"] = {a: v-levels[4][a] for a, v in levels[10].items()}
    levels["release"] = {a: levels[10][a]-v for a, v in core.items()}
    levels["rerank"] = {a: v-levels[4][a] for a, v in core.items()}
    for name, block in levels.items():
        for key, row in block.items():
            obs[f"{name}/{key}"] = row
            if key != "full/e":
                obs[f"{name}/full/e-{key}"] = block["full/e"]-row
    for arm in ("q", "b"):
        diff = "/full/e-full/"+arm
        check(np.allclose(obs["delta"+diff], obs["release"+diff]+obs["rerank"+diff],
                          rtol=0, atol=1.e-14), "broken expansion identity")
    return obs


def summarize(data, groups, draws=DRAWS):
    """Mean of article means with paired t, deletions and exponential weights."""
    members = [np.flatnonzero(groups == label) for label in sorted(set(groups))]
    n = len(members)
    check(n > 1, "need multiple articles")
    q, u = [float(stdtrit(n-1, p)) for p in (.975, .95)]
    rng = np.random.default_rng(SEED)
    raw = rng.exponential(size=(draws, n))
    result = {}
    for key, values in data.items():
        article = [100*math.fsum(values[ids])/len(ids) for ids in members]
        mean = math.fsum(article)/n
        err = math.sqrt(math.fsum((x-mean)**2 for x in article) / (n*(n-1)))
        leave = [math.fsum(article[:i]+article[i+1:])/(n-1) for i in range(n)]
        boot = np.average(np.broadcast_to(article, raw.shape), axis=1, weights=raw)
        result[key] = dict(point=mean, se=err, lower=mean-q*err, upper=mean+q*err,
                           low05=mean-u*err, pooled=100*math.fsum(values)/len(values),
                           delete=[min(leave), max(leave)], weighted=np.quantile(boot, [.025, .975]))
    return result


def compare(panels, groups, full, acts, y, tags=TAGS, draws=DRAWS):
    worst, scalars, vectors = 0., 0, 0
    for subset, keep in (("full", full), ("all", np.ones_like(full))):
        block = panels[subset]
        check(block["n"] == int(keep.sum()) and block["groups"] == len(set(groups[keep])),
              "panel sizes changed")
        for metric in ("em", "f1"):
            data = {k: a[keep] for k, a in quantities(y[metric], acts, tags).items()}
            check(set(MAIN+INTERACTIONS).issubset(data), "missing targets")
            for key, record in summarize(data, groups[keep], draws).items():
                vectors += 1
                for name, want in record.items():
                    got = np.asarray(block[metric][key][name])
                    check(got.shape == np.shape(want), "shape mismatch")
                    gap = float(np.abs(got-want).max())
                    check(gap <= TOL, f"mismatch {subset}/{metric}/{key}/{name}")
                    worst = max(worst, gap)
                    scalars += int(got.size)
    return dict(checked=scalars, vectors=vectors, max_error=worst, tolerance=TOL)


def locks(m, c):
    """Require all three promoted reports and the corresponding pre-grade seals."""
    paths = (m.LOCK, m.ROOT/"prereg"/c.window.SEAL, m.ROOT/"prereg"/c.SEAL)
    reports = (m.ASSESS, m.ASSESS.parent/c.window.OUT, m.ASSESS.parent/c.OUT)
    pins = (m.pins(), c.window._pins(m), c._pins(m))
    digests, records = {}, []
    for i, (path, report, source) in enumerate(zip(paths, reports, pins)):
        for file in (path, report):
            check(file.is_file() and not file.is_symlink(), "unavailable record")
            digests[file.name] = m.sha(file)
        lock = json.loads(path.read_bytes())
        z = json.loads(report.read_bytes())
        check(lock["pins"] == z["pins"] == source, "pin mismatch")
        check(z["forecast" if i == 0 else "seal"] == digests[path.name], "report seal mismatch")
        check(lock["job"].isdigit() and z["job"].isdigit(), "missing source jobs")
        records.append(z)
    check(records[0]["digests"] == records[1]["digests"] == records[2]["digests"],
          "published grades differ")
    check(records[2]["draws"] == DRAWS and records[2]["seed"] == SEED and tuple(m.TAGS) == TAGS,
          "draws, seed or judges changed")
    return digests, records[2]


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    from rank2 import span_panel as m, span_calibrate as c
    from rank2.decision import save
    dest = m.enroll.private()/"check_span_calibrate.json"
    files, report = locks(m, c)
    path = m.ROOT/"prereg"/c.SEAL
    digest, fresh, panel, acts, published = c._sealed(m, path)
    check(digest == report["seal"] and fresh["cost"] == report["cost"]
          and fresh["fit"]["cheap"] == report["cheap"], "fit mismatch")
    check(locks(m, c)[0] == files, "records changed before replay")
    src = json.loads(m.stage.payload())
    refs = {q["id"]: [x["text"] for x in q["answers"]] for article in src["data"]
            for paragraph in article["paragraphs"] for q in paragraph["qas"]}
    check(len(refs) == m.stage.EXPECTED_QUESTIONS, "reference coverage")
    _, grades = replay._grades([r.answers for r in panel.rows], [refs[r.id] for r in panel.rows])
    h = panel.history
    y = {}
    for index, metric in enumerate(("em", "f1")):
        a = grades[:, :, index]
        y[metric] = a[~h]
        check(m.digest(a[h]) == fresh["history"][metric] and
              m.digest(a[~h]) == report["digests"][metric] and
              np.array_equal(y[metric], published[metric]), "graded outputs differ")
    verified = intent(panel, grades[h, :, 0], acts, fresh["fit"])
    numerical = compare(report["panels"], panel.groups[~h], panel.full[~h], acts, y)
    check(locks(m, c)[0] == files, "changed records")
    save(dest, dict(job=os.environ["SLURM_JOB_ID"], **{"pass": True}, code=m.sha(Path(__file__)),
                    files=files, actions=verified, targets=list(MAIN+INTERACTIONS), **numerical,
                    scope="All three seals and published grade digests. Shared archived scores, locked "
                          "fit replay and ridge solver. Separate EM/F1, priority, lexical, agreement "
                          "and verdict features, ridge stationarity, learned and raw actions, paired "
                          "article t, deletion and exponential intervals. Window and cheap portfolio "
                          "selection rely on the original locks. Both grades and both populations."))
    print("PASS", numerical["checked"], numerical["max_error"], flush=True)


if __name__ == "__main__":
    main()
