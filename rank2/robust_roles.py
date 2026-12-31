"""B=192 role-specific deletion diagnostics for the locked RB2 and College panels."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from rank2.acquire import ROOT, sha
from rank2.cohort import split
from rank2.decision import K, save
from rank2.panel import BASE
from rank2.replay import bank, FIELDS
from rank2.structure import datafiles
from rank2.tournament import lock
from rank2.utility import utility, prob

TASKS = ("rb", "college_math")
METHODS = ("halveearly", "halvepair", "direct", "pair")
NAMES = tuple(f"{a}-{b}" for a, b in zip(METHODS[::2], METHODS[1::2]))
BUDGET, LABS, PERMS = 192, 4096, 128
EVIDENCE = ROOT / "rank2/evidence"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def named(values):
    return {k: np.asarray(v).tolist() for k, v in zip(NAMES, values, strict=True)}


def read(path):
    return json.loads(path.read_text())


def changed(ids, archived):
    """Compare each file against source positions. Never realign by ID."""
    flags = np.zeros(len(ids), bool)
    require(len(archived) == len(ids), "ID array size")
    for i, (x, y) in enumerate(zip(ids, archived)):
        flags[i] = str(x) != str(y)
    return flags


def rb_groups(panels):
    import pyarrow.parquet as pq
    p, = datafiles("rbsource")
    source = pq.read_table(p, columns=["id", "subset"], use_threads=False)
    ids = source["id"].to_pylist()
    strata = np.array(source["subset"].to_pylist())
    issues = read(EVIDENCE / "cohort.json")["rb_issues"]
    files = sorted(datafiles("rb"))
    require([p.stem for p in files] == list(panels[0].models), "archive roster")
    changes = np.zeros(len(ids), np.int32)
    for p in files:
        # As in cohort.rb_check, compare at the exact original positions.
        mask = changed(ids, read(p)["id"])
        check = issues[p.stem]
        require(not check["text_errors"] and dict(Counter(strata[mask])) == check["id_change"],
                "cohort ID audit mismatch")
        changes += mask
    positions = []
    for panel, role in zip(panels, ("selection", "deployment")):
        keys = np.asarray(split("rb", role))
        require(np.array_equal(panel.strata, strata[keys]), "domain alignment")
        positions.append(keys)
    domains = sorted(set(panels[0].strata.tolist()))
    require(set(domains) == set(panels[1].strata), "different source sets")
    masks = {d: tuple(x.strata == d for x in panels) for d in domains}
    masks["id_changed"] = tuple(changes[ix] > 0 for ix in positions)
    return masks, dict(domains=domains, changed_in_source=int((changes > 0).sum()),
                       files_with_changes=sum(bool(v["id_change"]) for v in issues.values()))


def long_slots(lengths):
    require(lengths.ndim == 3 and lengths.shape[2] == 2 and (lengths > 0).all()
            and (lengths <= 8192).all(), "invalid tokenizer lengths")
    return (lengths > 4096).any(2)


def college_groups(panels):
    masks = []
    for x, role in zip(panels, ("selection", "deployment")):
        name = f"college_math_{role}"
        with np.load(BASE / "panels" / (name + ".npz"), allow_pickle=False) as f:
            lengths = f["tokens"]
        # The panel fingerprint covers only the core arrays. Independently
        # authenticate each optional length column from the locked token bank.
        measure = read(EVIDENCE / "measurement" / (name + ".json"))["source"]
        require(not measure["excluded"] and lengths.shape == x.y.shape + (2,), "token panel")
        for col, tag in enumerate(("q17", "l1")):
            meta = EVIDENCE / f"{tag}_bank.json"
            require(measure[tag]["plan"]["source"] == sha(meta), "token bank")
            digests = read(meta)[name]["arrays"]
            with np.load(BASE / "encoded" / tag / (name + ".npz"), allow_pickle=False) as f:
                ref, offset = f["ref"], f["offset"]
            for key, v in (("ref", ref), ("offset", offset)):
                require(hashlib.sha256(v.tobytes()).hexdigest() == digests[key], "token index")
            require(np.array_equal(lengths[:, :, col], np.diff(offset)[ref]), "token alignment")
        flag = long_slots(lengths)
        require(flag.any(1).sum() == measure["rows_over4096"], "flagged prompt count")
        masks.append(flag)
    return {"over4096": tuple(m.any(1) for m in masks)}, masks


def probability(winners, judges):
    """Input axes [..., lab, method]. Output axes [..., method, judge]."""
    require((winners >= 0).all() and (winners < judges).all(), "unknown winner")
    return np.stack([(winners == j).mean(-2) for j in range(judges)], axis=-1)


def diff(p):
    return p[..., ::2, :] - p[..., 1::2, :]


def gain(p, mu):
    return (diff(p) * mu[..., None, :]).sum(-1)


def cells(p, q, mu, kept):
    """p/q use all/retained selection. mu/kept use all/retained deployment."""
    base = gain(p, mu)
    s, d, both = gain(q, mu), gain(p, kept), gain(q, kept)
    return dict(unchanged=base, selection_only=s, deployment_only=d, both=both,
                selection_shift=s-base, deployment_shift=d-base, joint_shift=both-base,
                interaction=both-s-d+base)


def se(x):
    return x.std(0, ddof=1) / np.sqrt(len(x))


def verify_main(main, p, mu):
    ref = main["estimates"][str(BUDGET)]
    for method, row in zip(METHODS, p):
        q = ref["methods"][method]
        require(np.array_equal(row, q["freq"]) and abs(row @ mu - q["utility"]) < 1e-12,
                "main selection replication")
    require(all(abs(g - ref["contrasts"][name]["gain"]) < 1e-12
                for name, g in named(gain(p, mu)).items()), "main gain replication")


def points(x, k, u, masks, main):
    """Reproduce main banks exactly. Each omitted roster indexes the same banks."""
    j = x.s.shape[-1]
    n = main["replicates"]
    require(8 <= n <= 32 and n % 8 == 0 and main["episodes"][str(BUDGET)] == n * LABS
            and main["permutations"] == PERMS, "main simulation size")
    rosters = {"all": np.arange(len(x.y))}
    rosters.update({name: np.flatnonzero(~s) for name, (s, _) in masks.items() if s.any()})
    reps = {name: [] for name in rosters}
    costs = {name: [] for name in rosters}
    for h in range(32):
        seed = main["seed"] + 100 + h*10
        b = bank(x, k, seed, PERMS)
        for name, rows in rosters.items():
            if name == "all" and h >= n:
                continue
            a = b.runs(BUDGET, seed+1, LABS, METHODS, rosters=rows[None])[0]
            reps[name].append(probability(a[..., 0], j))
            costs[name].append(np.column_stack((a[:, :, 1:].mean(0),
                                                (a[:, :, 1] < BUDGET*j).mean(0))))
        if h+1 == n:
            verify_main(main, np.mean(reps["all"], 0), u.mean(0))
        if h+1 >= n and (h+1) % 8 == 0:
            worst = max(se(gain(np.stack(reps[key if s.any() else "all"]), mu))[0]
                        for key, (s, d) in masks.items() for mu in [u.mean(0), u[~d].mean(0)])
            if worst <= .0005:
                break
    probs = {name: np.stack(v) for name, v in reps.items()}
    methods = {}
    for key, pp in probs.items():
        methods[key] = {}
        for i, method in enumerate(METHODS):
            p = pp.mean(0)[i]
            raw = np.mean(costs[key], 0)[i]
            methods[key][method] = dict(
                banks=len(pp), freq=p.tolist(), freq_mcse=se(pp[:, i]).tolist(),
                switch=float(1 - p @ p),
                tv_from_full=float(abs(p - probs["all"].mean(0)[i]).sum() / 2),
                **dict(zip([*FIELDS[1:], "below_cap_rate"], raw.tolist(), strict=True)))
    return probs, methods, float(worst)


def role_report(masks, u, probs):
    base = probs["all"]
    p, mu = base.mean(0), u.mean(0)
    out = {}
    for key, (s, d) in masks.items():
        selection_key = key if s.any() else "all"
        alt = probs[selection_key]
        q, kept = alt.mean(0), u[~d].mean(0)
        values = cells(p, q, mu, kept)
        rec = dict(excluded_selection=int(s.sum()), excluded_deployment=int(d.sum()),
                   selection_key=selection_key, deployment_weight=float(d.mean()),
                   gains={name: named(v) for name, v in values.items()},
                   mcse_both=named(se(gain(alt, kept))),
                   methods_both=dict(zip(METHODS, (q @ kept).tolist(), strict=True)))
        if d.any():
            subgroup = gain(p, u[d].mean(0))
            rec["excluded_fixed_selection"] = named(subgroup)
            rec["excluded_reselected"] = named(gain(q, u[d].mean(0)))
            rec["contribution"] = named(d.mean() * subgroup)
            require(np.allclose(values["unchanged"], (1-d.mean()) * values["deployment_only"]
                                + d.mean() * subgroup, rtol=0, atol=1e-12), "group sum")
        # Use paired bank variation where the number of banks agrees.
        if len(alt) == len(base):
            rec["mcse_joint_shift"] = named(se(gain(alt, kept) - gain(base, mu)))
        else:
            rec["mcse_joint_shift_upper"] = named(se(gain(alt, kept)) + se(gain(base, mu)))
        out[key] = rec
    return out


def bootstrap_rosters(rng, strata, masks, count):
    """Keep every column in its original stratum, including omission status."""
    signatures = np.column_stack([np.unique(strata, return_inverse=True)[1], *masks])
    groups = np.unique(signatures, axis=0, return_inverse=True)[1].reshape(-1)
    out = np.empty((count, len(strata)), np.int32)
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        out[:, ix] = rng.choice(ix, (count, len(ix)))
    return out


def intervals(a):
    return np.moveaxis(np.quantile(a, [.025, .975], axis=0), 0, -1)


def bootstrap(x, t, k, u, masks, seed, fixed, banks=8, outer=128, inner=512):
    """Paired prompt resampling across full and omitted populations, independent roles."""
    methods = {key: [] for key in ["all", *[k for k, (s, _) in masks.items() if s.any()]]}
    estimates = {key: [] for key in masks}
    for g in range(banks):
        start = seed + 100*g
        rng = np.random.default_rng(start)
        S = bootstrap_rosters(rng, x.strata, [s for s, _ in masks.values()], outer)
        D = bootstrap_rosters(rng, t.strata, [d for _, d in masks.values()], outer)
        b = bank(x, k, start+1, PERMS)
        half = {}
        for i, (key, rows) in enumerate(methods.items()):
            r = S if key == "all" else S[:, ~masks[key][0]]
            runs = b.runs(BUDGET, start+2+i, inner, METHODS, rosters=r)
            rows.append(probability(runs[..., 0], u.shape[1]))
            half[key] = probability(runs[:, :inner//2, :, 0], u.shape[1])
        p = methods["all"][-1]
        test = u[D]
        mu = test.mean(1)
        for key, (s, d) in masks.items():
            q = methods[key][-1] if s.any() else p
            kept = test[:, ~d].mean(1)
            result = cells(p, q, mu, kept)
            short = cells(half["all"], half[key if s.any() else "all"], mu, kept)
            result["half_inner_both"] = short["both"]
            result["half_inner_joint_shift"] = short["joint_shift"]
            result["conditional_deployment_shift"] = gain(fixed, kept - mu)
            if d.sum() >= 2:
                result["conditional_excluded"] = gain(fixed, test[:, d].mean(1))
            estimates[key].append(result)
        print("role bootstrap", g+1, "/", banks, flush=True)
    return dict(seed=seed, banks=banks, outer=banks*outer, inner=inner,
                selection_order=list(methods),
                freq95={key: dict(zip(METHODS, intervals(np.concatenate(rows)).tolist(), strict=True))
                        for key, rows in methods.items()},
                gains95={key: {label: named(intervals(np.concatenate([x[label] for x in rows])))
                               for label in rows[0]} for key, rows in estimates.items()})


def domain_influence(p, u, domains, seed, draws=16384):
    """Fixed selection. Compare deployment deletions with random same-size partitions."""
    effects = u @ diff(p).T
    n = len(effects)
    flags = np.stack(list(domains.values()))
    require((flags.sum(0) == 1).all() and flags.any(1).all(), "domain partition")
    sizes = flags.sum(1)[:, None]
    means = (flags @ effects) / sizes
    full = effects.mean(0)
    shifts = sizes * (full - means) / (n - sizes)
    contribution = means * sizes / n
    require(np.allclose(contribution.sum(0), full, atol=1e-12, rtol=0), "domain sum")
    # Finite-population SD of the retained mean under simple random deletion.
    sd = np.sqrt(sizes / (n * (n-sizes))) * effects.std(0, ddof=1)
    z = np.divide(shifts, sd, out=np.zeros_like(shifts), where=sd > 1e-14)
    edges = np.r_[0, sizes[:-1, 0].cumsum()]
    rng = np.random.default_rng(seed)
    maximum = []
    centered = effects - full
    for start in range(0, draws, 128):
        count = min(draws-start, 128)
        idx = rng.permuted(np.broadcast_to(np.arange(n), (count, n)), axis=1)
        changes = -np.add.reduceat(centered[idx], edges, axis=1) / (n - sizes)
        null = np.divide(changes, sd, out=np.zeros_like(changes), where=sd > 1e-14)
        maximum.append(np.max(abs(null), axis=(1, 2)))
    maximum = np.concatenate(maximum)
    details = {}
    for i, key in enumerate(domains):
        a = abs(contribution[i])
        denom = abs(contribution).sum(0)
        share = np.divide(a, denom, out=np.zeros_like(a), where=denom > 1e-14)
        details[key] = dict(weight=float(sizes[i, 0]/n), absolute_contribution_share=named(share),
                            share_over_weight=named(share * n/sizes[i]),
                            deployment_shift=named(shifts[i]), random_deletion_sd=named(sd[i]),
                            standardized_shift=named(z[i]),
                            max_tail=named((1+(maximum[:, None] >= abs(z[i])).sum(0))/(1+draws)))
    return dict(seed=seed, draws=draws, equal_domain_gain=named(means.mean(0)),
                full=named(full), max_abs_reference95=float(np.quantile(maximum, .95)),
                domains=details)


def exposure(t, u, k, p, flags):
    """Integrate separately over random slates with and without a long slot."""
    n, slots = flags.shape
    hit = 1 - prob(slots, k)[(~flags).sum(1)]
    clean = u.copy()
    for i in np.flatnonzero(hit):
        short = ~flags[i]
        if short.sum() < k:
            clean[i] = 0
        else:
            clean[i] = utility(t.y[i, short][None], t.s[i, short][None], k)[0]
    no_hit = (clean * (1-hit[:, None])).mean(0)
    affected = u.mean(0) - no_hit
    mass = float(hit.mean())
    require((affected >= -1e-12).all() and (affected <= mass+1e-12).all(), "exposure")
    return dict(slot_count=int(flags.sum()), probability=mass,
                with_long=named(gain(p, affected/mass)) if mass else None,
                without_long=named(gain(p, no_hit/(1-mass))) if mass < 1 else None,
                contribution=named(gain(p, affected)),
                max_shift_historical_only=named(mass*abs(diff(p)[:, :2]).sum(1)))


def run(task):
    require(__debug__ and task in TASKS, "panel validation requires Python assertions")
    x, t, plan = lock(task)
    path = EVIDENCE / "decision" / f"{task}_main.json"
    main = read(path)
    k = K[task]
    require(main["task"] == task and main["plan"] == plan and main["kind"] == "main"
            and main["models"] == list(x.models) and main["k"] == k, "main metadata")
    for role, panel in zip(("selection", "deployment"), (x, t)):
        require(main[role]["sha256"] == panel.fingerprint(), "cached panel digest")
        name = f"{task}_{role}.json"
        require(sha(EVIDENCE / "measurement" / name) == sha(BASE / "panels" / name),
                "unverified panel record")
    if task == "rb":
        masks, meta = rb_groups((x, t))
    else:
        require(x.models[:2] == ("AceMath-7b", "AceMath-72b"), "historical indices")
        masks, tokens = college_groups((x, t))
        meta = dict(selection_flagged_slots=int(tokens[0].sum()))
    require(all((~s).any() and (~d).any() for s, d in masks.values()), "empty retained role")
    u = utility(t.y, t.s, k)
    probs, methods, worst = points(x, k, u, masks, main)
    p = probs["all"].mean(0)
    roles = role_report(masks, u, probs)
    if task == "rb":
        domains = {d: masks[d][1] for d in meta["domains"]}
        influence = domain_influence(p, u, domains, main["seed"]+6700)
        for d in domains:
            for name in NAMES:
                require(abs(influence["domains"][d]["deployment_shift"][name]
                            - roles[d]["gains"]["deployment_shift"][name]) < 1e-12,
                        "domain contrast")
        influence["ranges"] = {}
        for part in ("both", "selection_only", "deployment_only"):
            vals = np.array([[roles[d]["gains"][part][name] for name in NAMES] for d in domains])
            influence["ranges"][part] = named(np.stack([vals.min(0), vals.max(0)], axis=1))
        meta["influence"] = influence
    else:
        meta["slate_exposure"] = exposure(t, u, k, p, tokens[1])
    boot = bootstrap(x, t, k, u, masks, main["seed"]+7000, p)
    return dict(task=task, plan=plan, main_sha256=sha(path), models=x.models, k=k,
                selection_n=len(x.y), deployment_n=len(t.y), methods=METHODS,
                code=sha(Path(__file__)), replay=sha(Path(__file__).with_name("replay.cpp")),
                cohort=sha(EVIDENCE / "cohort.json"),
                budget=BUDGET, trials_per_bank=LABS, permutations=PERMS,
                first_bank_seed=main["seed"]+100, selection=methods,
                primary_max_mcse=worst, mcse_target_met=worst <= .0005,
                groups=roles, diagnostics=meta, bootstrap=boot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=TASKS)
    args = parser.parse_args()
    for task in args.tasks:
        output = Path(os.environ["RANK_PRIVATE"]) / f"{task}_robust_roles.json"
        require(not output.exists(), "output exists")
        save(output, run(task))
        print("Verified role sensitivity", task, flush=True)
