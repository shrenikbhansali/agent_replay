"""Exploratory, historical-fit one-verdict veto study. See veto_nq.md.

Only main() reads HELM inputs. Inputs to fit() contain no assessment grades.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from rank2.helm_controls import _normalize, controls


def take(x, idx):
    return x[np.arange(len(idx)), idx]


def weights(groups):
    _, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1. / (len(n) * n[ix])


def reliability(y, groups):
    """Group-exact historical EM. A stable sort prefers the lower original ID."""
    _, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    assert max(n) <= 3 and np.isin(y, [0., 1.]).all()
    units = 6 // n[ix]
    mu = (units @ y.astype(np.int64)) / units.sum()
    return np.argsort(-mu, kind="stable"), mu


def folds(groups):
    # Same deterministic group folds as helm_fit.crossfit.
    def salt(g):
        return hashlib.sha256(("rank2-forecast-0" + str(g)).encode()).hexdigest()
    mapping = {g: i % 5 for i, g in enumerate(sorted(set(groups), key=salt))}
    assert len(mapping) >= 5
    return np.array([mapping[g] for g in groups])


@dataclass
class Bank:
    groups: np.ndarray
    labels: np.ndarray
    support: np.ndarray
    lexical: np.ndarray
    scores: dict

    def rows(self, keep):
        return Bank(self.groups[keep], self.labels[keep], self.support[keep],
                    self.lexical[keep], {k: v[keep] for k, v in self.scores.items()})


def bank(groups, answers, passages, scores):
    """Precompute only slot-local lexical features. Class IDs are for equality only."""
    rows = []
    for row, passage in zip(answers, passages, strict=True):
        classes = {"": 0}
        para = " " + _normalize(passage) + " "
        vocabulary = set(para.split())
        slots = []
        for answer in row:
            norm = _normalize(answer)
            tokens = norm.split()
            pat = " " + norm + " "
            # Include overlapping occurrences, even with shared token boundaries.
            pos = para.find(pat) if norm else -1
            j, count = pos, 0
            while j >= 0:
                count += 1
                j = para.find(pat, j + 1)
            slots.append([classes.setdefault(norm, len(classes)), pos >= 0,
                          bool(norm), not answer.strip(), math.log1p(len(answer.strip())),
                          math.log1p(len(tokens)), len(tokens) == 1, any(c.isdigit() for c in norm),
                          math.log1p(count), pos / len(para) if pos >= 0 else 1.,
                          sum(c in vocabulary for c in tokens) / max(1, len(tokens)),
                          math.log(len(para))])
        rows.append(slots)
    z = np.array(rows, float)
    assert len(z) == len(groups) and z.shape[1] >= 4
    assert all(x.shape == z.shape[:2] and np.isfinite(x).all() for x in scores.values())
    return Bank(np.asarray(groups), z[:, :, 0].astype(int), z[:, :, 1].astype(bool),
                z[:, :, 1:], scores)


def features(data, menu, mu):
    """Use agreement from this menu only. Columns in historical priority order."""
    ids = data.labels[:, menu]
    support = data.support[:, menu]
    eq = (ids[:, :, None] == ids[:, None, :]) & (ids[:, :, None] > 0)
    votes = eq.sum(2)
    reliable = mu[menu]
    rank = np.arange(len(menu))
    vote_mass = (eq * reliable).sum(2)
    strongest = (eq * reliable).max(2)
    share = votes / len(menu)
    context = np.stack(np.broadcast_arrays(
        votes, np.log1p(votes), share, eq[:, :, :4].sum(2), vote_mass, strongest,
        reliable, 1. / (1. + rank), rank == 0, rank < 4,
        support.mean(1, keepdims=True), share.max(1, keepdims=True),
        support * reliable, support * share, support * np.log1p(votes),
        support * strongest, support * (rank < 4)), axis=2)
    return np.concatenate([data.lexical[:, menu], context], axis=2), votes


def verdict(score, support):
    # Solely the candidate's own logit margin and its lexical support.
    z = np.asarray(score, float)
    v = np.tanh(z / 6.)
    return np.stack([np.clip(z, -15., 15.), v, z > 0, v * support], axis=-1)


def sigmoid(z):
    return 1. / (1. + np.exp(-np.clip(z, -35., 35.)))


@dataclass
class Model:
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray

    def __call__(self, x):
        z = np.clip((x - self.center) / self.scale, -5., 5.)
        return sigmoid(z @ self.beta[1:] + self.beta[0])


def logistic(x, y, w, ridge=4.):
    """Fixed ridge and feature scaling. One unit of total weight per item on average."""
    d = x.shape[-1]
    assert x.shape[:-1] == y.shape and len(w) == len(y)
    assert np.isfinite(x).all() and np.isin(y, [0, 1]).all()
    if not len(y):  # no historical grade discordance
        return Model(np.zeros(d), np.ones(d), np.zeros(d + 1))
    x = x.reshape(-1, d)
    w = np.repeat(w, y.size // len(y)) / (y.size // len(y))
    y = y.ravel()
    assert np.isfinite(w).all() and (w > 0).all()
    center = w @ x / w.sum()
    scale = np.maximum(.1, np.sqrt(w @ ((x - center) ** 2) / w.sum()))
    z = np.column_stack([np.ones(len(x)), np.clip((x - center) / scale, -5., 5.)])
    penalty = np.r_[.2, np.full(d, ridge)]
    beta = np.zeros(d + 1)

    def loss(b):
        eta = z @ b
        return w @ (np.logaddexp(0., eta) - y * eta) + .5 * penalty @ (b ** 2)

    for _ in range(25):
        p = sigmoid(z @ beta)
        grad = z.T @ (w * (y - p)) - penalty * beta
        h = z.T @ ((w * p * (1. - p))[:, None] * z) + np.diag(penalty)
        step = np.linalg.solve(h, grad)
        if grad @ step < 1.e-9:
            break
        old = loss(beta)
        for _ in range(30):
            if loss(beta + step) <= old:
                break
            step *= .5
        else:
            raise ArithmeticError("Newton line search")
        beta += step
    assert np.isfinite(beta).all()
    return Model(center, scale, beta)


def anchor(data, core, mu):
    """A and its features. This function has no challenger argument."""
    assert len(core) == 4
    idx = data.support[:, core].argmax(1)
    a = core[idx]
    x = take(features(data, core, mu)[0], idx)
    support = take(data.support, a)
    xs = {k: np.column_stack([x, verdict(take(s, a), support)]) for k, s in data.scores.items()}
    return a, {"cheap": x, **xs}


def nominate(data, menu, a, x, votes, model):
    """Prefer a distinct nonempty answer. An unavailable alternative is a no-op."""
    prob = model(x)
    labels = data.labels[:, menu]
    support = data.support[:, menu]
    different = (labels != 0) & (labels != take(data.labels, a)[:, None])
    available = different.any(1)
    b = np.where(available, menu[np.where(different, prob, -1.).argmax(1)], a)
    assert np.array_equal(b != a, available)
    fixed = dict(H=np.full(len(a), menu[0]), A=a, B=b, learned=menu[prob.argmax(1)],
                 containment=menu[support.argmax(1)], plurality=menu[votes.argmax(1)],
                 supported_plurality=menu[np.where(support.any(1)[:, None] & ~support,
                                                   -1, votes).argmax(1)])
    return fixed


def richer(data, menu, x, key):
    """Calibrated full menu uses own verdict plus close-competitor information."""
    s = data.scores[key][:, menu].astype(float)
    gap = s - s.max(1, keepdims=True)
    win = (s[:, :, None] > s[:, None, :]).mean(2)
    return np.concatenate([x, verdict(s, data.support[:, menu]),
                           np.stack([win, gap == 0, np.tanh(gap / 6.)], axis=2)], axis=2)


def gate_features(data, menu, x, cheap_a, fixed):
    a, b = fixed["A"], fixed["B"]
    xa = take(x, np.argmax(menu[None, :] == a[:, None], axis=1))
    xb = take(x, np.argmax(menu[None, :] == b[:, None], axis=1))
    cheap = np.column_stack([cheap_a, xa, xb])
    result = {"cheap": cheap}
    for k, s in data.scores.items():
        va = verdict(take(s, a), take(data.support, a))
        vb = verdict(take(s, b), take(data.support, b))
        result["incumbent/" + k] = np.column_stack([cheap, va])
        result["endorse/" + k] = np.column_stack([cheap, vb])
        result["both/" + k] = np.column_stack([cheap, vb, va, vb[:, 1] - va[:, 1]])
    return result


@dataclass
class Predictions:
    fixed: dict
    override: dict


def onefit(train, y, held, extras=False):
    """Fit on train only and predict held. All decisions are original slot indices."""
    assert set(train.scores) == set(held.scores)
    seq, mu = reliability(y, train.groups)
    w = weights(train.groups) * len(y)
    a, file_a = anchor(train, seq[:4], mu)
    test_a, file_test = anchor(held, seq[:4], mu)
    ya = take(y, a)
    override = {"veto/" + k: 1. - logistic(x, ya, w)(file_test[k])
                for k, x in file_a.items()}
    x, votes = features(train, seq, mu)
    model = logistic(x, y[:, seq], w)
    train_fixed = nominate(train, seq, a, x, votes, model)
    held_x, held_votes = features(held, seq, mu)
    fixed = nominate(held, seq, test_a, held_x, held_votes, model)
    pair_x = gate_features(train, seq, x, file_a["cheap"], train_fixed)
    pair_test = gate_features(held, seq, held_x, file_test["cheap"], fixed)
    yb = take(y, train_fixed["B"])
    ok = ya != yb
    for k, px in pair_x.items():
        pair = logistic(px[ok], yb[ok], w[ok])
        override["pair/" + k] = pair(pair_test[k])
    for k in train.scores:
        clf = logistic(richer(train, seq, x, k), y[:, seq], w)
        fixed["full/" + k] = seq[clf(richer(held, seq, held_x, k)).argmax(1)]
        fixed["max/" + k] = seq[held.scores[k][:, seq].argmax(1)]
    # Same A-veto across menus. Recompute lexical voting locally without retraining.
    menus = {"all": seq}
    more = {}
    if extras:
        assert len(seq) >= 10
        menus.update(core=seq[:4], top10=seq[:10], tail10=np.r_[seq[:4], seq[-6:]])
        for name in ("core", "top10", "tail10"):
            m = menus[name]
            xx, vv = features(held, m, mu)
            more[name] = nominate(held, m, test_a, xx, vv, model)
    return Predictions(fixed, override), menus, more


def crossfit(data, y):
    fid = folds(data.groups)
    out = Predictions({}, {})
    for i in range(5):
        keep = fid == i
        pred, _, _ = onefit(data.rows(~keep), y[~keep], data.rows(keep))
        for src, dst in [(pred.fixed, out.fixed), (pred.override, out.override)]:
            for key, z in src.items():
                dst.setdefault(key, np.empty(len(y), dtype=z.dtype))[keep] = z
    return out


def bestkey(values):
    mx = max(values.values())
    return next(k for k, v in values.items() if v >= mx - 1.e-12)


def threshold(signal, gain, w):
    """Strictly greater selects B. Break ties toward fewer raw vetoes."""
    assert ((signal >= 0) & (signal <= 1)).all()
    grid = np.linspace(1., 0., 11)
    benefit = {float(t): float(w @ (gain * (signal > t))) for t in grid}
    cut = bestkey(benefit)
    return dict(cut=cut, oof_gain=100 * benefit[cut],
                oof_trigger=100 * float(w @ (signal > cut)))


def decisions(pred, thresholds):
    a, b = pred.fixed["A"], pred.fixed["B"]
    triggers = {k: v > thresholds[k]["cut"] for k, v in pred.override.items()}
    acts = {k: np.where(use, b, a) for k, use in triggers.items()}
    return {**pred.fixed, **acts}, triggers


BASELINES = ("H", "A", "containment", "plurality", "supported_plurality", "learned",
             "B", "veto/cheap", "pair/cheap")


def choose(oof, y, groups, score_keys):
    w = weights(groups)
    gain = take(y, oof.fixed["B"]).astype(float) - take(y, oof.fixed["A"])
    thresholds = {k: threshold(signal, gain, w) for k, signal in oof.override.items()}
    actions, _ = decisions(oof, thresholds)
    utility = {k: float(w @ take(y, v)) for k, v in actions.items()}
    cheap = bestkey({k: utility[k] for k in BASELINES})
    full = {}
    for k in score_keys:
        candidates = [cheap, "veto/" + k, "pair/incumbent/" + k, "pair/endorse/" + k,
                      "pair/both/" + k, "full/" + k, "max/" + k]
        full[k] = bestkey({name: utility[name] for name in candidates})
    return dict(cheap=cheap, portfolio=full, thresholds=thresholds,
                oof_percent={k: 100. * u for k, u in utility.items()})


def fit(train, y, held):
    """Freeze threshold and portfolio choices from history alone."""
    assert not set(train.groups) & set(held.groups)
    choice = choose(crossfit(train, y), y, train.groups, train.scores)
    pred, menus, more = onefit(train, y, held, extras=True)
    actions, triggers = decisions(pred, choice["thresholds"])
    actions["cheap"] = actions[choice["cheap"]]
    for k, name in choice["portfolio"].items():
        actions["portfolio/" + k] = actions[name]
    return choice, actions, triggers, pred.override, menus, more


def breakdown(a, b, oracle, trigger, different):
    """One row per question. Trigger is the unmodified decision before a no-op."""
    use = np.asarray(trigger, bool)
    value = np.where(use, b, a)
    repair = use * (1. - a) * b
    damage = use * a * (1. - b)
    missed = (~use) * (1. - a) * b
    fail = oracle - np.maximum(a, b)
    assert (fail >= 0).all() and np.array_equal(value - a, repair - damage)
    assert np.array_equal(oracle - value, fail + missed + damage)
    return dict(value=value, gain=value - a, trigger=use, switch=use & different,
                false_veto=use * a, repaired=repair, damage=damage,
                missed=missed, nomination_failure=fail, oracle_gap=oracle - value)


def area(signal, a, b, w):
    """Group-weighted AUROC on opposing, consequential disagreement types."""
    up = (1. - a) * b * w
    down = a * (1. - b) * w
    if not up.sum() or not down.sum():
        return None
    _, ix = np.unique(signal, return_inverse=True)
    high = np.bincount(ix, weights=up)
    low = np.bincount(ix, weights=down)
    return float((high @ (np.cumsum(low) - .5 * low)) / (high.sum() * low.sum()))


def pooled(rows, tags):
    """Mean per-question realized utilities of single-judge policies."""
    out = {}
    for name in rows:
        if name.split("/")[-1] == tags[0]:
            root = name.rsplit("/", 1)[0]
            out[root] = np.mean([rows[root + "/" + t] for t in tags], axis=0)
        elif name.split("/")[-1] not in tags:
            out[name] = rows[name]
    return out


def rate_rows(y, menu, acts, triggers):
    a, b = (take(y, acts[k]) for k in ("A", "B"))
    oracle = y[:, menu].max(1)
    different = acts["A"] != acts["B"]
    rows = dict(menu_oracle=oracle, pair_oracle=np.maximum(a, b), no_B=~different,
                available_repair=(1. - a) * b, at_risk=a * (1. - b),
                nomination_failure=oracle - np.maximum(a, b))
    for key, use in triggers.items():
        z = breakdown(a, b, oracle, use, different)
        if key in acts:
            assert np.array_equal(z["value"], take(y, acts[key]))
        rows[key] = z.pop("value")
        for field, v in z.items():
            rows[field + "/" + key] = v
    for key, ids in acts.items():
        rows[key] = take(y, ids)
    return rows


def contrasts(rows):
    """Pair every policy with A and focus comparisons on the prespecified E veto."""
    names = ["A", "H", "learned", "veto/cheap", "veto/q", "veto/b", "cheap",
             "pair/cheap", "pair/endorse/e", "pair/incumbent/e", "pair/both/e",
             "max/e", "full/e", "portfolio/e", "pair_oracle", "menu_oracle"]
    out = {"veto/e-" + k: rows["veto/e"] - rows[k] for k in names if k in rows}
    for key in ("cheap", "learned", "A"):
        if key in rows:
            out["pair_oracle-" + key] = rows["pair_oracle"] - rows[key]
    for k in ("pair/endorse", "pair/incumbent", "pair/both", "full", "max", "portfolio"):
        if k + "/e" in rows:
            out[k + "/e-" + k + "/q"] = rows[k + "/e"] - rows[k + "/q"]
            out[k + "/e-A"] = rows[k + "/e"] - rows["A"]
    return out


def points(rows, w):
    return {name: 100. * float(w @ x) for name, x in rows.items()}


def report(data, y, fit_result, tags, stats):
    """Conditional assessment uncertainty only. No refitting on bootstrap replicates."""
    choice, actions, triggers, signals, menus, more = fit_result
    assert np.isin(y, [0, 1]).all()
    y = y.astype(float)
    w, d = stats.weights(data.groups)
    assert np.allclose(w, weights(data.groups), rtol=0., atol=1.e-12)
    rows = rate_rows(y, menus["all"], actions, triggers)
    core = menus["all"][:4]
    novel = ~(take(data.labels, actions["B"])[:, None] == data.labels[:, core]).any(1)
    entrant = ~np.isin(actions["B"], core)
    assert np.all(~novel | entrant)
    rows.update(novel_B=novel, entrant_B=entrant, novel_repair=novel * rows["available_repair"])
    combined = pooled(rows, tags)
    combined.update(novel_veto_gain=novel * combined["gain/veto/e"],
                    familiar_veto_gain=~novel * combined["gain/veto/e"])
    checks = contrasts(combined)
    a, b = (take(y, actions[k]) for k in ("A", "B"))
    sa, sb = (take(data.support, actions[k]) for k in ("A", "B"))
    different = actions["A"] != actions["B"]
    out = dict(history_fit=choice, n=len(y), groups=len(set(data.groups)),
               means=stats.columns(combined, w, d), contrasts=stats.columns(checks, w, d),
               component_percent=points(rows, w),
               disagreement_auc={k: area(v, a, b, w) for k, v in signals.items()})
    judges = {}
    for tag in tags:
        sub = {key.rsplit("/", 1)[0] if key.endswith("/" + tag) else key: value
               for key, value in rows.items() if key.endswith("/" + tag)
               or key.split("/")[-1] not in tags}
        judges[tag] = stats.columns(contrasts(sub), w, d)
    out["judge_contrasts"] = judges
    subsets = {}
    for name, keep in {"both_supported": different & sa & sb,
                       "neither_supported": different & ~sa & ~sb,
                       "same_support": different & (sa == sb),
                       "different_support": different & (sa != sb)}.items():
        g = data.groups[keep]
        rec = dict(n=int(keep.sum()), groups=len(set(g)),
                   repairs=int(((a == 0) & (b == 1) & keep).sum()),
                   at_risk=int(((a == 1) & (b == 0) & keep).sum()))
        if rec["groups"] > 1:
            ws, ds = stats.weights(g)
            cells = {k: v[keep] for k, v in {**checks, **combined}.items() if k in checks or
                     k in ("available_repair", "at_risk", "A", "B", "veto/e", "veto/q",
                           "veto/cheap", "repaired/veto/e", "damage/veto/e", "cheap")}
            rec["estimates"] = stats.columns(cells, ws, ds)
            rec["disagreement_auc"] = {k: area(v[keep], a[keep], b[keep], ws)
                                       for k, v in signals.items() if k.startswith("veto/")}
            del ds
        subsets[name] = rec
    out["support"] = subsets
    transfer = {}
    # Reuse original triggers, including where no distinct nominee exists.
    # A-only gates are the only valid reusable decisions here.
    reusable = {k: v for k, v in triggers.items()
                if k == "veto/cheap" or k.startswith(("veto/e/", "veto/q/"))}
    baseline = combined["gain/veto/e"]
    for name, fixed in more.items():
        assert np.array_equal(fixed["A"], actions["A"])
        sub = pooled(rate_rows(y, menus[name], fixed, reusable), tags)
        assert np.array_equal(sub["false_veto/veto/e"], combined["false_veto/veto/e"])
        sub.update(contrasts(sub))
        sub["gain_delta_vs_all"] = sub["gain/veto/e"] - baseline
        sub["pair_oracle_delta_vs_all"] = sub["pair_oracle"] - combined["pair_oracle"]
        sub["learned_delta_vs_all"] = sub["learned"] - combined["learned"]
        transfer[name] = stats.columns(sub, w, d)
    out["reuse"] = transfer
    return out


def costs(ref, sizes, a, b):
    """No cross-question cache. Deduplicate the post-truncation rendered input IDs."""
    n, t = ref.shape
    assert n and (np.asarray(sizes) > 0).all()
    assert ref.min() >= 0 and ref.max() < len(sizes)
    ra, rb = take(ref, a), take(ref, b)
    distinct = a != b
    both = np.column_stack([ra, rb])
    out = {}
    for name, ids, nominal in [("cheap", ref[:, :0], 0), ("A", ra[:, None], n),
                               ("B", rb[distinct, None], int(distinct.sum())),
                               ("AB", both[distinct], 2 * int(distinct.sum())),
                               ("all", ref, n * t)]:
        sorted_ids = np.sort(ids, axis=1)
        first = np.ones_like(ids, dtype=bool)
        first[:, 1:] = sorted_ids[:, 1:] != sorted_ids[:, :-1]
        calls = int(first.sum())
        tokens = int(sizes[sorted_ids[first]].sum())
        out[name] = dict(nominal=nominal, calls=calls, tokens=tokens,
                         calls_per_item=calls / n, tokens_per_item=tokens / n)
    out["A_after_nomination"] = dict(out["B"])
    out["A_after_nomination"]["tokens"] = int(sizes[ra[distinct]].sum())
    out["A_after_nomination"]["tokens_per_item"] = out["A_after_nomination"]["tokens"] / n
    return out


def role(method):
    if method in BASELINES:
        return "cheap"
    for prefix, key in (("veto/", "A"), ("pair/incumbent/", "A_after_nomination"),
                        ("pair/endorse/", "B"), ("pair/both/", "AB"),
                        ("max/", "all"), ("full/", "all")):
        if method.startswith(prefix):
            return key
    raise ValueError(method)


def main():
    import argparse
    from rank2 import helm_assess as h, helm_panel as p, helm_fit as f
    from rank2.acquire import ROOT, sha
    from rank2.decision import save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-shuffle", action="store_true",
                        help="omit the protected-shuffle diagnostic if unavailable")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    job = os.environ["SLURM_JOB_ID"]
    root = Path(os.environ["RANK_PRIVATE"])
    assert job.isdigit() and root.resolve() == (p.BASE / job).resolve()
    assert root.is_dir() and not root.is_symlink() and not (root.stat().st_mode & 0o077)
    files = [Path(__file__), Path(__file__).with_suffix(".md"), p.LOCK]
    evid = ROOT / "rank2/evidence"
    proof, published = evid / "helm_agree.json", evid / "helm_assessment.json"
    files.extend([proof, published])
    if not args.no_shuffle:
        from rank2 import bag_compare as bc
        bag = evid / "bag_assessment.json"
        files.append(bag)

    def pins():
        return {str(k.resolve().relative_to(ROOT)): sha(k) for k in files}

    src = pins()
    auth = json.loads(proof.read_bytes())
    assert sha(published) == auth["assessment"] and sha(p.LOCK) == auth["forecast"]
    primary = json.loads(published.read_bytes())
    assert primary["pins"] == p.pins() and primary["forecast"] == sha(p.LOCK)
    if not args.no_shuffle:
        extra = json.loads(bag.read_bytes())
        assert extra["forecast"] == sha(p.LOCK) and extra["pins"] == bc.provenance()
    train, held, digest, lock = p.assess()
    assert held.signature() == primary["assessment"]
    seq = np.asarray(lock["selection"]["c"]["order"])
    assert np.array_equal(seq, reliability(train.y["c"], train.groups)[0])
    _, ids = p.e.enrollment()
    sel = np.asarray(ids["select"])
    for side, keep in [(train, sel), (held, ~sel)]:
        assert np.array_equal(np.asarray(ids["indices"])[keep], side.index)
        assert np.array_equal(np.asarray(ids["groups"])[keep], side.groups)
    train_x, held_x = {}, {}
    for tag in p.DIRECT:
        for condition in ("cq", "ce"):
            key = condition[-1] + "/" + tag
            train_x[key] = train.scores[condition][tag]
            held_x[key] = held.scores[condition][tag]
            assert f.token(f.winners(seq, held_x[key])) == lock["actions"][condition]["actions"][tag]
    if not args.no_shuffle:
        stage, more_ids = bc.stage.enrollment()
        assert stage["source"]["mapping"] == stage["mapping"] and more_ids == ids
        for tag in p.DIRECT:
            raw, rec = bc.score.process(tag)
            assert rec == json.loads(bc.score.report(tag).read_bytes())
            assert rec["cells"]["b"]["parity"]["pearson"] >= .98
            key = "b/" + tag
            train_x[key], held_x[key] = raw["b"][0][sel], raw["b"][0][~sel]
            assert f.token(f.winners(seq, held_x[key])[:, [3, -1]]) == extra["actions"]["b"][tag]

    def inputs(side, scores):
        return bank(side.groups, side.answers["c"], side.passage["e"], scores)

    test_data = inputs(held, held_x)
    results = fit(inputs(train, train_x), train.y["c"], test_data)
    choice, acts, _, _, _, _ = results
    baseline = controls(held.answers["c"], seq, held.passage["e"])
    assert np.array_equal(acts["A"], baseline["containment"][:, 3])
    for name in ("plurality", "supported_plurality", "containment"):
        assert np.array_equal(acts[name], baseline[name][:, -1])
    for k, score in held_x.items():
        assert np.array_equal(acts["max/" + k], f.winners(seq, score)[:, -1])
    costs_by_model = {}
    sources = [(p.enc, ["cq", "ce"])]
    if not args.no_shuffle:
        sources.append((bc.score.e, ["b"]))
    for encoder, arms in sources:
        for tag in p.DIRECT:
            rendered, _ = encoder.read(tag)
            size = np.diff(rendered["offset"])
            for cond in arms:
                key = cond[-1] + "/" + tag
                ref = rendered["ref"][encoder.rows(rendered, len(sel))[cond]][~sel]
                budgets = costs(ref, size, acts["A"], acts["B"])
                budgets["portfolio"] = budgets[role(choice["portfolio"][key])]
                costs_by_model[key] = budgets
            del rendered
    result = report(test_data, held.y["c"], results, p.DIRECT, h)
    result.update(job=job, exploratory=True, pins=src, assessment=sha(published),
                  forecast=digest, draws=h.DRAWS, seed=h.SEED, metric=p.METRIC,
                  history_rows=len(train.index), history_groups=len(set(train.groups)),
                  score_costs=costs_by_model, protected_shuffle=not args.no_shuffle)
    assert pins() == src and p.pins() == lock["pins"] and digest == sha(p.LOCK)
    if not args.no_shuffle:
        assert bc.provenance() == extra["pins"]
    save(root / "veto_nq.json", result)
    print("PASS", len(train.index), len(held.index), len(costs_by_model))


if __name__ == "__main__":
    main()
