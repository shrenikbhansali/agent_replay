"""Post-review diagnostics on one already assessed archive per invocation.

Run inside rank2/cpu.sh with python3 -m rank2.information_shift
--study helm|ground --forecast-sha HEX --assessment-sha HEX.
Only audit() needs protected readers. No row records or texts are exported.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = dict(helm=2026123182, ground=2026123193)
DRAWS = 16384
REWARD = ("l1", "q17", "q4", "tulu")
DIRECT = ("ms24", "o332", "q314")
TAGS = REWARD + DIRECT
METHODS = ("raw", "offset")
LEVEL = ("value", "exposure", "association", "other_generator", "other_normalized", "other_literal")
MOVE = ("change", "normalized", "literal", "gain", "loss", "flat", "net",
        "same_normalized_grade_diff", "same_literal_grade_diff")


def weights(groups, linked, draws, seed):
    """Primary mean, equal-question sensitivity, then paired multiplier draws."""
    _, ix, size = np.unique(groups, return_inverse=True, return_counts=True)
    ids, block = np.unique(linked, return_inverse=True)
    assert len(ids) > 1 and ix.shape == block.shape == (len(groups),)
    assert len(set(zip(ix, block))) == len(size)
    z = np.empty((draws+2, len(groups)))
    z[0] = 1./size[ix]
    z[1] = 1.
    z[2:] = np.random.default_rng(seed).exponential(size=(draws, len(ids)))[:, block]
    z[2:] *= z[0]
    return z / z.sum(1, keepdims=True)


def _summary(z, names):
    n = len(z)-2
    assert z.shape == (n+2, len(names)) and np.isfinite(z).all()
    lo = int(np.floor(.025*(n+1)))-1
    hi = n-1-lo
    assert 0 <= lo < hi
    cuts = np.partition(z[2:], [lo, hi], axis=0)[[lo, hi]]
    return {k: dict(point=float(100*x), equal_row=float(100*r),
                    lower=float(100*a), upper=float(100*b))
            for k, x, r, a, b in zip(names, z[0], z[1], *cuts)}


def _classes(answers, normalize):
    """Codes mean equality only within one row. Include normalized empty strings."""
    def codes(row):
        seen = {}
        return [seen.setdefault(normalize(x), len(seen)) for x in row]
    return np.array([codes(row) for row in answers])


def _changes(i, j, row, norm, literal):
    g = (i != j)
    s = norm[row, i] != norm[row, j]
    l = literal[row, i] != literal[row, j]
    assert (s <= l).all() and (l <= g).all()
    return g, s, l


def _draws(w, y, mu, order, actions, tag, norm, literal):
    """Integrate each generator margin on the same questions as its mean grade."""
    n, t = y.shape
    h = order[0]
    ii = np.arange(n)
    centered = y-mu[0]
    lev, move, shares, index = {}, {}, {}, {}
    for method, suffix in zip(METHODS, ("", "_offset")):
        for k, bank in actions.items():
            u = bank[tag+suffix]
            assert u.shape == (n, t) and u.dtype.kind in "iu"
            assert (u[:, 0] == h).all()
            assert np.isin(u[:, 3], order[:4]).all() and np.isin(u[:, -1], order).all()
            assert np.array_equal(u[:, 3] != u[:, -1], ~np.isin(u[:, -1], order[:4]))
            for width, a in (("S", u[:, 3]), ("A", u[:, -1])):
                key = (method, k, width)
                index[key] = a
                used = np.unique(a)
                p = w @ (a[:, None] == used)
                assert np.max(abs(p.sum(1)-1)) < 1.e-11
                share = np.zeros(t)
                share[used] = p[0]
                shares["/".join(key)] = share
                exposure = np.einsum("bi,bi->b", p, mu[:, used])
                grade = y[ii, a]
                value = w @ grade
                association = value-exposure
                # Row difficulty also cancels because every policy releases one answer.
                assert abs(association[0] - w[0] @ (
                    centered[ii, a]-centered.mean(1))) < 1.e-11
                changed = w @ np.column_stack(_changes(a, h, ii, norm, literal))
                assert abs(1-share[h]-changed[0, 0]) < 1.e-11
                lev[key] = np.column_stack((value, exposure, association, changed))

    def movement(name, new, old=None):
        a, b = index[new], h if old is None else index[old]
        before = mu[:, h] if old is None else lev[old][:, 0]
        g, s, l = _changes(a, b, ii, norm, literal)
        d = y[ii, a]-y[ii, b]
        m = w @ np.column_stack((g, s, l, d > 0, d < 0, g & (d == 0), d,
                                 ~s & (d != 0), ~l & (d != 0)))
        assert np.max(abs(m[:, 0]-m[:, 3:6].sum(1))) < 1.e-11
        assert np.max(abs(m[:, 6]-lev[new][:, 0]+before)) < 1.e-11
        move[name] = m

    for k in actions:
        for method in METHODS:
            movement(method+"/"+k+"_D", (method, k, "A"), (method, k, "S"))
        for width in ("S", "A"):
            movement("offset-raw/"+k+"_"+width, ("offset", k, width), ("raw", k, width))
            for method in METHODS:
                movement(method+"/"+k+"_"+width+"-H", (method, k, width))
                if k != "e":
                    movement(method+"/e-"+k+"_"+width, (method, "e", width), (method, k, width))
    return lev, move, shares


def _contrasts(levels, conditions, h):
    out = {}
    for k in conditions:
        s, a = (levels[k, v] for v in ("S", "A"))
        for name, v in (("H", h), ("S", s), ("A", a), ("D", a-s), ("S-H", s-h), ("A-H", a-h)):
            out[k+"_"+name] = v
    for i, j in (("e", "q"), ("e", "w"), ("w", "q")):
        if i in conditions and j in conditions:
            for name in ("H", "S", "A", "D", "S-H", "A-H"):
                out[i+"-"+j+"_"+name] = out[i+"_"+name]-out[j+"_"+name]
            out[i+"_A-"+j+"_S"] = out[i+"_A"]-out[j+"_S"]
    return out


def _readout(payload, conditions, h):
    lev, moves, shares = payload
    out = dict(moves={k: _summary(v, MOVE) for k, v in moves.items()},
               share_pct={k: (v*100).tolist() for k, v in shares.items()})
    table = {}
    for m in METHODS:
        table[m] = _contrasts({(k, x): v for (j, k, x), v in lev.items() if j == m}, conditions, h)
    table["offset_delta"] = {k: v-table["raw"][k] for k, v in table["offset"].items()}
    for m, vals in table.items():
        assert all(np.max(abs(v[:, 0]-v[:, 1]-v[:, 2])) < 1.e-10 for v in vals.values())
        out[m] = {k: _summary(v, LEVEL) for k, v in vals.items()}
    return out


def panel(w, y, order, answers, actions, normalize):
    """Analyze one candidate bank. No matching of generators by historical rank."""
    y = np.asarray(y, dtype=float)
    n, t = y.shape
    order = np.asarray(order)
    assert w.shape[1] == n and t > 4 and np.array_equal(np.sort(order), np.arange(t))
    assert w.min() >= 0 and np.max(abs(w.sum(1)-1)) < 1.e-11
    assert np.isin(y, [0., 1.]).all() and set(actions) in ({"q", "e"}, {"q", "e", "w"})
    norm, literal = _classes(answers, normalize), _classes(answers, lambda x: x)
    assert norm.shape == literal.shape == (n, t)
    mu = w @ y
    h = np.zeros((len(w), len(LEVEL)))
    h[:, :2] = mu[:, order[0], None]
    out = {}
    for name, tags in (("rm", REWARD), ("direct", DIRECT)):
        # Exposure is linear in the action mixture for the common grade matrix
        # within each draw. Couple the same member across all paired contrasts.
        total = ({}, {}, {})
        for tag in tags:
            one = _draws(w, y, mu, order, actions, tag, norm, literal)
            out[tag] = _readout(one, actions, h)
            for acc, part in zip(total, one):
                for k, x in part.items():
                    acc[k] = acc.get(k, 0.) + x/len(tags)
        out[name] = _readout(total, actions, h)
    return dict(grade_pct=(100*mu[0]).tolist(), policies=out)


class Checks:
    def __init__(self):
        self.n = 0
        self.max_error = 0.

    def close(self, a, b, key):
        diff = abs(float(a)-float(b))
        if not diff < 1.e-8:
            raise ArithmeticError("locked mismatch in "+key)
        self.n += 1
        self.max_error = max(self.max_error, diff)

    def match(self, cell, stats, key, negative=False):
        for name in ("point", "lower", "upper"):
            other = {"lower": "upper", "upper": "lower"}.get(name, name) if negative else name
            self.close(-cell[other] if negative else cell[name], stats[key][name], key)


def helm_checks(check, result, fit, scope, origin, linked):
    """Use the alias in each source mode separately, even with paired rows."""
    raw = result["policies"]
    stats = scope["subsets"]["linked"]["estimates"] if linked else scope["all"]
    tags = {t: (t, "raw") for t in TAGS+("direct",)}
    tags.update({t+"_offset": (t, "offset") for t in TAGS+("direct",)})
    for family in ("rm", "direct"):
        for key in ("P", "F", "O"):
            tag = fit[family]["P" if key == "O" else key]
            tags[family+"_"+key] = tag, ("offset" if key == "O" else "raw")
    conditions = ("q", "e", "w") if origin == "c" else ("q", "e")
    for alias, (tag, how) in tags.items():
        if linked and alias not in TAGS+("direct", "rm_P"):
            continue
        tab = raw[tag][how]
        for k in conditions:
            slug = origin+k
            for level in ("H", "S", "A", "D", "S-H"):
                cell = tab[k+"_"+level]["value"]
                if not linked:
                    check.match(cell, stats, slug+"/"+alias+"/"+level)
                    if level in ("H", "S", "A"):
                        check.close(cell["point"], scope["curves"][slug][alias][
                            {"H": 0, "S": 3, "A": -1}[level]], "HELM curve")
                check.match(cell, stats, ("" if linked else "compare/")+alias+"_"+slug+"_"+level)
            if not linked and alias != "direct_offset":
                move = raw[tag]["moves"][how+"/"+k+"_D"]
                for m, field in (("change", "switched"), ("loss", "damage"), ("gain", "gain"), ("flat", "flat")):
                    check.match(move[m], stats, slug+"/events/"+alias+"/"+field)
        for k, record in tab.items():
            if not (re.match(r"[ew]-q_[HSAD]$", k) or re.match(r"[ew]_(A-H|A-q_S)$", k)
                    or k in ("e-w_A", "e-w_S", "e-w_D")):
                continue
            key = re.sub("[qew]", lambda x: origin+x.group(), k)
            check.match(record["value"], stats, ("" if linked else "compare/")+alias+"_"+key)
    if origin == "c":
        for k, tag, key, negative in (
            ("rm_S-A", fit["rm"]["P"], "q_D", True),
            ("rm_S-H", fit["rm"]["P"], "q_S-H", False),
            ("lm_interaction", "direct", "e-q_D", False),
            ("lm_D_E", "direct", "e_D", False),
            ("lm_minus_D_Q", "direct", "q_D", True),
            ("lm_D_E-W", "direct", "e-w_D", False),
        ):
            cell = raw[tag]["raw"][key]["value"]
            check.match(cell, stats, k, negative)
            if not linked:
                check.match(cell, scope["primary"], k, negative)


def ground_checks(check, result, selection, stats, linked):
    for alias in TAGS+("rm", "direct", "P"):
        tag = selection if alias == "P" else alias
        tab = result["policies"][tag]
        for how, suffix in zip(METHODS, ("", "_offset")):
            key = alias+suffix
            if linked and key not in DIRECT+("P", "rm", "direct", "P_offset", "direct_offset"):
                continue
            for k, record in tab[how].items():
                if not (k.startswith("w-q_") or "_A-" in k and not k.endswith("_A-H")):
                    check.match(record["value"], stats, key+"/"+k)
        if not linked:
            for k in ("q_D", "e_D", "w_D", "e-q_D", "e-w_D"):
                check.match(tab["offset_delta"][k]["value"], stats, alias+"/offset_delta_"+k)
            for k in ("q_D", "e_D", "w_D", "e-q_S", "e-q_A", "e-w_S", "e-w_A"):
                for m in ("change", "gain", "loss", "net"):
                    check.match(tab["moves"]["raw/"+k][m], stats, "moves/"+alias+"/"+k+"_"+m)


def replay(a, b, origin, fit, plans):
    """Reproduce raw and offset actions and check every prefix against the seal."""
    from rank2.menu import offsets
    from rank2.expansion import token, winners

    y = a.y[origin] if origin else a.y
    order = np.asarray(fit["order"])
    assert np.allclose(a.w@y, fit["means"], atol=1.e-12, rtol=0)
    actions, slopes, residual_scale = {}, {}, {}
    for slug, rec in plans.items():
        if not slug.startswith(origin):
            continue
        k = slug[len(origin):]
        assert set(rec["slopes"]) == set(TAGS)
        slopes[k] = rec["slopes"]
        actions[k], residual_scale[k] = {}, {}
        for tag in TAGS:
            x, u = a.scores[slug][tag], b.scores[slug][tag]
            adjusted, beta = offsets(x, u, y, a.w)
            assert abs(beta-slopes[k][tag]) < 1.e-9
            xc = x-x.mean(1, keepdims=True)
            rms = np.sqrt(a.w@np.square(xc-a.w@xc).mean(1))
            residual_scale[k][tag] = float(100*rms*slopes[k][tag])
            for key, scores in ((tag, u), (tag+"_offset", adjusted)):
                v = winners(order, scores)
                assert token(v) == rec["actions"][key], "changed historical policy"
                actions[k][key] = v
    return actions, dict(order=order.tolist(), beta=slopes, beta_residual_sd_pp=residual_scale)


def analyze(study, a, b, seal, result, normalize, draws=DRAWS):
    seed = SEEDS[study]
    assert seed == result["seed"] and draws == result["draws"]
    assert set(a.groups).isdisjoint(b.groups) and set(a.donors).isdisjoint(b.donors)
    helm = study == "helm"
    plans = seal["actions"] if helm else seal["main"]["plans"]
    check = Checks()
    out = {}
    for origin in (("c", "o") if helm else ("",)):
        fit = seal["selection"][origin] if helm else seal["main"]["fit"]
        selection = fit["rm"]["P"] if helm else fit["selection"]["P"]
        assert selection in REWARD
        actions, info = replay(a, b, origin, fit, plans)
        assert set(actions) == ({"q", "e"} if origin == "o" else {"q", "e", "w"})
        y = b.y[origin] if helm else b.y
        answers = b.answers[origin] if helm else b.answers
        report = dict(P=selection, **info)
        for key, linked in (("primary", False), ("linked", True)):
            unit = b.donors if linked else b.groups
            w = weights(b.groups, unit, draws, seed)
            assert np.allclose(w[0], b.w, atol=1.e-13, rtol=0)
            z = panel(w, y, fit["order"], answers, actions, normalize)
            if helm:
                helm_checks(check, z, fit, result["metrics"]["quasi_exact_match"], origin, linked)
            else:
                ground_checks(check, z, selection, result["main"][key]["stats"], linked)
            report[key] = z
            del w
        out[origin or "qa"] = report
    assert check.n > 0
    return dict(study=study, metric="quasi_exact_match" if helm else "main",
                history=len(a.index), questions=len(b.index), groups=len(set(b.groups)),
                linked_groups=len(set(b.donors)), seed=seed, draws=draws,
                panels=out, checked=check.n, max_error=check.max_error)


def _unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate field")
    return dict(pairs)


def _gate(study, forecast, assessment):
    if not __debug__ or study not in SEEDS:
        raise PermissionError("enable assertions and name one archive")
    if not all(re.fullmatch("[0-9a-f]{64}", pin) for pin in (forecast, assessment)):
        raise PermissionError("two SHA256 digests required")
    files = (ROOT/f"prereg/rank2_{study}_forecast.json", ROOT/f"rank2/evidence/{study}_assessment.json")
    pair = []
    for path, pin in zip(files, (forecast, assessment)):
        if not path.is_file() or path.is_symlink():
            raise PermissionError("promoted study artifact missing")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise PermissionError("unexpected artifact")
        pair.append(json.loads(raw, object_pairs_hook=_unique))
    f, z = pair
    assert f["sealed"] is True and f["assessment"]["grades"] is None
    assert z["forecast" if study == "helm" else "lock"] == forecast
    assert z["seed"] == SEEDS[study] and z["draws"] == DRAWS
    return f, z


def audit(study, forecast, assessment):
    f, z = _gate(study, forecast, assessment)
    code = sha256(Path(__file__).read_bytes()).hexdigest()
    if study == "helm":
        from rank2 import helm_panel as p
        from rank2.helm_controls import _normalize
        assert f["pins"] == p.pins() == z["pins"]
        a, b, digest, _ = p.assess()
        assert digest == forecast and b.signature() == z["assessment"]
        normalizer = "NQ controls, NFKC lowercase, delete ASCII punctuation, remove articles, collapse whitespace"
    else:
        from rank2 import ground_panel as p, ground_fit
        from rank2.ground_panel import _normalize
        from rank2.identity_aux import compare
        assert f["pins"] == p.pins()
        a, b, src = p.history()
        replayed, _ = ground_fit.forecast(a, b, src)
        compare({k: v for k, v in f.items() if k != "job"}, replayed)
        _gate(study, forecast, assessment)
        p._open(b, False, forecast)
        assert b.signature() == z["assessed"]
        normalizer = "QA abstention rule, NFKC casefold, collapse whitespace, strip trailing spaces and .!?"
    assert tuple(p.REWARDS) == REWARD and tuple(p.DIRECT) == DIRECT
    assert p.LOCK == ROOT/f"prereg/rank2_{study}_forecast.json"
    assert a.signature() == f["history"] and p.pins() == f["pins"]
    report = analyze(study, a, b, f, z, _normalize)
    assert p.pins() == f["pins"] and code == sha256(Path(__file__).read_bytes()).hexdigest()
    _gate(study, forecast, assessment)
    return dict(code=code, forecast=forecast, assessment=assessment,
                forecast_job=f["job"], assessment_job=z["job"], normalizer=normalizer,
                units="percent or percentage points except native beta, counts and indices",
                guide=dict(
                    scope="Post-review, assessment rows only. Fixed history, policies and recorded grades.",
                    draws="Point and paired 95% multiplier intervals weight groups equally, then rows within group. "
                          "Linked uses donor-linked multipliers with the original weights. Equal_row is descriptive.",
                    mixture="direct and rm average member payoffs and selection probabilities. "
                            "All paired comparisons hold the member fixed.",
                    policy="H is order[0]. S is the historical four, A all, D=A-S. P indexes a reward tag. "
                           "Order and share_pct use original zero-based columns. A zero slope can still "
                           "break a historical tie through floating point rounding of the offsets.",
                    slope="beta_residual_sd_pp scales beta by historical score RMS after removing row and "
                          "generator means, then by 100.",
                    decomposition="value=exposure+association. Exposure is the dot product of marginal "
                                  "generator shares and assessment generator means, both recomputed in "
                                  "every draw. Association is a descriptive covariance.",
                    comparison="other_* compares to H. Normalization includes empty outputs and does not imply "
                               "equal grades. offset_delta and all contrasts subtract each field including "
                               "rates. moves gives actual paired switch rates, gains and losses. "
                               "same_*_grade_diff counts grade disagreement despite string equality, "
                               "as a percentage of all questions under the indicated weighting."),
                direct=list(DIRECT), rm=list(REWARD), **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=SEEDS, required=True)
    parser.add_argument("--forecast-sha", required=True)
    parser.add_argument("--assessment-sha", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    dest = Path(os.environ["RANK_PRIVATE"])
    job = os.environ["SLURM_JOB_ID"]
    assert job.isdigit() and dest.resolve() == (ROOT/".bench/rank2"/job).resolve()
    assert not dest.is_symlink() and dest.is_dir() and not dest.stat().st_mode & 0o077
    path = dest/f"information_shift_{args.study}.json"
    assert not path.exists() and not path.is_symlink()
    report = audit(args.study, args.forecast_sha, args.assessment_sha)
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as fp:
        json.dump(dict(job=job, **report), fp, allow_nan=False, separators=(",", ":"))
        fp.write("\n")
    tmp.replace(path)
    print("PASS", args.study, report["checked"], report["max_error"])


if __name__ == "__main__":
    main()
