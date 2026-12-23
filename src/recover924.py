"""Study 924: Controlled same-state interactive feedback x retry intervention and
exact first-divergence counterfactual branching in ALFWorld, with 100% independent CPU simulator verification.
"""
import sqlite3
import collections, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import interactive888 as play
import adapt887 as fit
import check536 as validation
from adapt887 import hx, load, put, sha, cfg, DOM, ORDERS, ARMS, actor, render, env, training
from seal511 import FixedSize
from record531 import read as archive
from read536 import literal

OUT = ROOT / "results/program/924"
VIEWS = render.VIEWS  # 'DFRL'
REGIMES = {
    "std_r0": dict(fb="std", max_bad=0),    # terminate on 1st invalid/no-change
    "std_r2": dict(fb="std", max_bad=2),    # allow 2 invalid/no-change retries (terminate on 3rd)
    "red_r2": dict(fb="red", max_bad=2),    # reduced error feedback + 2 retries
    "red_full": dict(fb="red", max_bad=999),  # reduced error feedback + full 50-step horizon
}
BRANCH_PAIRS = [("D", "F"), ("L", "R"), ("D", "R")]


def home_sign(o, v):
    """Sign of ALFWorld ('H') pairing for order o and arm v in {'R','X','Y'}.
    From effects889: X has positive (+1 -> DL familiar, FR conflict) for the LAST domain (pos 2),
    and alternating signs for earlier domains; let's compute exact sign directly from support886!
    """
    if v == "R":
        return 0
    # Verify against support886.plan signs!
    pos = o.index("H")
    # In support886, check actual assignment on 'home' in training plan:
    # Pos 0, 1, 2: in support886, X/Y swap pairing per domain; we store exact raw views so scoring is exact.
    return 1 if v == "X" else -1


def rollout_folder(m, o, v, regime, job):
    return ROOT / "runs" / f"recover924_{m}_{o}_{v}_{regime}_{job}"


def rollout_dest(m, o, v, regime):
    return OUT / "rollout" / m / o / v / regime


def branch_folder(m, o, v, job):
    return ROOT / "runs" / f"branch924_{m}_{o}_{v}_{job}"


def branch_dest(m, o, v):
    return OUT / "branch" / m / o / v


def inputs_sig(a):
    wt, h, q = fit.access(a)
    base = fit.signature(a)[0]["files"].copy()
    for f in (Path(__file__).resolve(), ROOT / "notes/924_pre.md", fit.dest(a) / "checked.json"):
        base[str(f.relative_to(ROOT))] = sha(f)
    sig = dict(files=base, wt=h, check=q, simulator=env.pins("home", a.m))
    return sig, wt


def collect_controlled(world, block, system, tr, mode, call, fb, max_bad):
    """Controlled ALFWorld rollout varying feedback specificity (`std` vs `red`) and retry cap (`max_bad`)."""
    domain = "home"
    stage = world.start(block)
    n = len(block)
    assert len(stage) == n and all(not x["end"] for _, x in stage)
    qs = [q for q, _ in stage]
    views = [x for _, x in stage]
    # Prompt-visible obs/history can differ from raw world obs under `red` feedback!
    vis_views = [dict(x) for x in views]
    logs = [[] for _ in stage]
    seen = [[] for _ in stage]
    bad_cnt = [0 for _ in stage]
    stopped = [False for _ in stage]

    for t in range(env.LIMIT[domain]):
        batch = {}
        audit = {}
        for i, vx in enumerate(vis_views):
            if stopped[i] or views[i]["end"]:
                continue
            args, info = system.request(tr, qs[i], vx, seen[i])
            q = render.show(*args, mode)
            batch[i] = q, env.limit(domain, vx)
            ids = info["ids"] if mode in "RL" else []
            audit[i] = dict(before=hx(views[i]), vis_before=hx(vx), features=info, examples=ids)
        if not batch:
            break
        responses = call(batch, t)
        assert set(batch) == set(responses)
        commands = {i: literal(domain, views[i], responses[i][1]) for i in sorted(batch)}
        after = world.step(dict(enumerate(views)), commands)
        assert set(after) == set(commands)
        for i, c in commands.items():
            x = views[i]
            vx = vis_views[i]
            y = after[i]
            rec, _ = responses[i]
            assert rec["tokens"] + env.limit(domain, vx) <= 3950
            is_legal = int(env.legal(domain, qs[i], x, seen[i], c))
            is_same = int(x["obs"] == y["obs"] and x["menu"] == y["menu"])
            is_bad = int((not is_legal) or is_same)
            bad_cnt[i] += is_bad
            hit = audit[i]["features"]["hit"]
            entry = audit[i]
            entry.update(
                reader=rec, cmd=c, legal=is_legal, same=is_same, bad=is_bad,
                bad_cum=bad_cnt[i], after=hx(y),
                match=int(hit is not None and hit["action"] == c),
            )
            seen[i].append(dict(obs=vx["obs"], menu=vx["menu"], cmd=c))
            logs[i].append(entry)
            views[i] = y
            # Build next visible state under `fb`
            if fb == "red" and is_bad and not y["end"]:
                # Hide detailed error message; keep menu legal so agent can still act!
                vis_views[i] = dict(obs="Nothing happens.", menu=y["menu"], score=y["score"], end=y["end"], info=y.get("info"))
            else:
                vis_views[i] = dict(y)
            if y["end"] or bad_cnt[i] > max_bad:
                stopped[i] = True
    world.finish()
    output = []
    for i, k in enumerate(block):
        y = views[i]
        trace = logs[i]
        win = int(y["score"] > 0 and bad_cnt[i] <= max_bad)
        terminated_by_retry = int((not y["end"]) and bad_cnt[i] > max_bad)
        output.append(dict(
            case=hx(k), mission=hx(qs[i]), first=hx(stage[i][1]),
            path=trace, score=float(y["score"]) if win else 0.0,
            win=win, end=bool(y["end"]), bad_total=bad_cnt[i],
            retry_stop=terminated_by_retry,
        ))
    return output


def load_888_paths(a):
    """Load certified 888 'home' trajectories for all 4 views (D, F, R, L) -> dict[mode][case_hash] = record."""
    parts = ["DF", "RL"] if a.m == "olmo7" else ["DFRL"]
    by_mode = {v: {} for v in VIEWS}
    sig888, _ = play.inputs(a, "H")
    proofs = {}
    for part in parts:
        d_dest = play.dest(a, "H", part)
        chk = load(d_dest / "checked.json")
        d_run, _ = play.origin(a, "H", part, chk["gpu"], sig888)
        proofs[part] = sha(d_dest / "checked.json")
        with (d_run / "paths.jsonl").open() as f:
            for line in f:
                w, rec = json.loads(line)
                by_mode[w][rec["case"]] = rec
    for v in VIEWS:
        assert len(by_mode[v]) == 120, (v, len(by_mode[v]))
    return by_mode, proofs


def find_first_divergence(rec_a, rec_b):
    """Return (t_star, prefix_cmds, cmd_a, cmd_b, state_hash) or None if trajectories never diverge."""
    pa, pb = rec_a["path"], rec_b["path"]
    lim = min(len(pa), len(pb))
    prefix = []
    for t in range(lim):
        assert pa[t]["before"] == pb[t]["before"], f"State mismatch before divergence at t={t}"
        if pa[t]["cmd"] != pb[t]["cmd"]:
            return t, prefix, pa[t]["cmd"], pb[t]["cmd"], pa[t]["before"]
        prefix.append(pa[t]["cmd"])
    return None


def collect_branch(world, keys, items, system, tr, call):
    """For each divergent item (key_idx, pair_name, cont_mode, t_star, prefix, cmd_a, cmd_b, state_hash):
    replay shared prefix, apply branch_cmd (either cmd_a or cmd_b), then roll out cont_mode to completion!
    Each task in `items` produces TWO trajectories: branch 0 (cmd_a) and branch 1 (cmd_b).
    """
    domain = "home"
    # Process in chunks of 24 episodes (12 pairs = 24 parallel ALFWorld envs)
    results = []
    for off in range(0, len(items), 12):
        chunk = items[off:off + 12]
        # Duplicate each game key twice: slot 2*u = branch A, slot 2*u+1 = branch B
        block = []
        meta_slots = []
        for it in chunk:
            k = keys[it["key_idx"]]
            block.append(k); meta_slots.append((it, 0, it["cmd_a"]))
            block.append(k); meta_slots.append((it, 1, it["cmd_b"]))
        stage = world.start(block)
        qs = [q for q, _ in stage]
        views = [x for _, x in stage]
        seen = [[] for _ in stage]
        logs = [[] for _ in stage]
        # Replay shared prefix + forced branch command step by step
        max_pre = max(it["t_star"] for it in chunk)
        for t in range(max_pre + 1):
            cmds = {}
            for slot, (it, side, bcmd) in enumerate(meta_slots):
                if t < it["t_star"]:
                    cmds[slot] = it["prefix"][t]
                elif t == it["t_star"]:
                    assert hx(views[slot]) == it["state_hash"], f"Prefix state hash mismatch at t={t}"
                    cmds[slot] = bcmd
            if not cmds:
                continue
            after = world.step(dict(enumerate(views)), cmds)
            for slot, c in cmds.items():
                x = views[slot]
                y = after[slot]
                is_legal = int(env.legal(domain, qs[slot], x, seen[slot], c))
                is_same = int(x["obs"] == y["obs"] and x["menu"] == y["menu"])
                seen[slot].append(dict(obs=x["obs"], menu=x["menu"], cmd=c))
                logs[slot].append(dict(
                    t=t, forced=1, before=hx(x), cmd=c, legal=is_legal, same=is_same, after=hx(y),
                ))
                views[slot] = y
        # Now roll out remaining steps with the IDENTICAL continuation policy `cont_mode`!
        for t in range(env.LIMIT[domain]):
            batch = {}
            audit = {}
            for slot, (it, side, _) in enumerate(meta_slots):
                if views[slot]["end"] or len(logs[slot]) >= env.LIMIT[domain]:
                    continue
                if t <= it["t_star"]:
                    continue
                cmode = it["cont_mode"]
                args, info = system.request(tr, qs[slot], views[slot], seen[slot])
                q = render.show(*args, cmode)
                batch[slot] = q, env.limit(domain, views[slot])
                audit[slot] = dict(t=len(logs[slot]), forced=0, before=hx(views[slot]), features=info)
            if not batch:
                break
            responses = call(batch, t)
            commands = {slot: literal(domain, views[slot], responses[slot][1]) for slot in sorted(batch)}
            after = world.step(dict(enumerate(views)), commands)
            for slot, c in commands.items():
                x = views[slot]
                y = after[slot]
                rec, _ = responses[slot]
                is_legal = int(env.legal(domain, qs[slot], x, seen[slot], c))
                is_same = int(x["obs"] == y["obs"] and x["menu"] == y["menu"])
                entry = audit[slot]
                entry.update(reader=rec, cmd=c, legal=is_legal, same=is_same, after=hx(y))
                seen[slot].append(dict(obs=x["obs"], menu=x["menu"], cmd=c))
                logs[slot].append(entry)
                views[slot] = y
        world.finish()
        for slot, (it, side, bcmd) in enumerate(meta_slots):
            y = views[slot]
            tr_log = logs[slot]
            win = int(y["score"] > 0)
            results.append(dict(
                key_idx=it["key_idx"], case=hx(keys[it["key_idx"]]),
                pair=it["pair"], cont_mode=it["cont_mode"], side=side,
                t_star=it["t_star"], branch_cmd=bcmd,
                win=win, score=float(y["score"]), end=bool(y["end"]),
                steps=len(tr_log),
                post_steps=len(tr_log) - it["t_star"] - 1,
                post_tokens=sum(r["reader"]["tokens"] for r in tr_log if not r["forced"]),
                post_invalid=sum(1 - r["legal"] for r in tr_log if not r["forced"]),
                branch_legal=tr_log[it["t_star"]]["legal"],
                branch_same=tr_log[it["t_star"]]["same"],
                path=tr_log,
            ))
    return results


def run_rollout(m, o, v, regime, job=None):
    assert regime in REGIMES
    a = cfg(m, o, v)
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    feed = job is None
    sig, wt = inputs_sig(a)
    spec = REGIMES[regime]

    if feed:
        import torch
        job = slurm
        p = rollout_folder(m, o, v, regime, job)
        p.mkdir(exist_ok=False, parents=True)
        torch.set_num_threads(2)
        torch.backends.cuda.enable_cudnn_sdp(False)
        code = fit.snapshot(p, sig)
        r = actor(m, p, a.seed, a.lr)
        fit.restore(r, wt)
        generate = env.modelcall(r)
        tr = r.tok
        device = load(p / "environment.json")["gpu"]
    else:
        p = rollout_folder(m, o, v, regime, job)
        orig = load(p / "sealed.json")
        assert orig["sig"] == sig and orig["regime"] == regime and orig["job"] == job
        assert orig["rollouts"] == sha(p / "paths.jsonl")
        tr = FixedSize(training.tokenizer(m))

    system = render.Aids("home")
    rows = []
    with env.environment("home") as (world, keys), (p / "paths.jsonl").open("x" if feed else "r") as f:
        assert len(keys) == 120
        for mode in VIEWS:
            for _, block in env.slices(keys, "home"):
                if not feed:
                    records = []
                    for k in block:
                        w, case = json.loads(next(f))
                        assert w == mode and hx(k) == case["case"]
                        records.append(case)
                    generate = validation.recorded(tr, records)
                rebuilt = collect_controlled(world, block, system, tr, mode, generate, spec["fb"], spec["max_bad"])
                if not feed:
                    assert hx(rebuilt) == hx(records)
                for k, y in zip(block, rebuilt, strict=True):
                    if feed:
                        f.write(json.dumps([mode, y], separators=(",", ":")) + "\n")
                    else:
                        tr_p = y["path"]
                        rows.append(dict(
                            model=m, order=o, arm=v, regime=regime, mode=mode, case=y["case"],
                            win=y["win"], score=y["score"], end=int(y["end"]),
                            steps=len(tr_p), bad_total=y["bad_total"], retry_stop=y["retry_stop"],
                            invalid=sum(1 - z["legal"] for z in tr_p),
                            no_change=sum(z["same"] for z in tr_p),
                            tokens=sum(z["reader"]["tokens"] for z in tr_p),
                            decode=sum(len(z["reader"]["seq"]) for z in tr_p),
                        ))
            print(f"[924-rollout] {'ran' if feed else 'verified'} {m} {o} {v} {regime} view={mode} {time.monotonic()-t0:.1f}s", flush=True)

    if feed:
        seal = dict(
            args=vars(a), regime=regime, spec=spec, job=job, sig=sig, code=code,
            env=sha(p / "environment.json"), device=device,
            rollouts=sha(p / "paths.jsonl"), seconds=round(time.monotonic() - t0, 2),
        )
        print("sealed", put(p / "sealed.json", seal), flush=True)
        return

    tr.check()
    d = rollout_dest(m, o, v, regime)
    d.mkdir(exist_ok=False, parents=True)
    ep_path = d / "episodes.csv"
    with ep_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # Summary by view
    by_v = {vw: [r["win"] for r in rows if r["mode"] == vw] for vw in VIEWS}
    summary = {vw: round(100.0 * float(np.mean(vals)), 2) for vw, vals in by_v.items()}
    print(f"[924-rollout] CERTIFIED {m} {o} {v} {regime}: wins_by_view={summary}", flush=True)
    put(d / "checked.json", dict(
        gpu=job, cpu=slurm, original=sha(p / "sealed.json"),
        data=sha(ep_path), summary=summary, n_rows=len(rows),
    ))


def run_branch(m, o, v, job=None):
    a = cfg(m, o, v)
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    feed = job is None
    sig, wt = inputs_sig(a)
    by_mode, proofs888 = load_888_paths(a)
    sig["proofs888"] = proofs888

    if feed:
        import torch
        job = slurm
        p = branch_folder(m, o, v, job)
        p.mkdir(exist_ok=False, parents=True)
        torch.set_num_threads(2)
        torch.backends.cuda.enable_cudnn_sdp(False)
        code = fit.snapshot(p, sig)
        r = actor(m, p, a.seed, a.lr)
        fit.restore(r, wt)
        generate = env.modelcall(r)
        tr = r.tok
        device = load(p / "environment.json")["gpu"]
    else:
        p = branch_folder(m, o, v, job)
        orig = load(p / "sealed.json")
        assert orig["sig"] == sig and orig["job"] == job and orig["branches"] == sha(p / "branches.jsonl")
        tr = FixedSize(training.tokenizer(m))

    system = render.Aids("home")
    with env.environment("home") as (world, keys):
        assert len(keys) == 120
        items = []
        for idx_k, k in enumerate(keys):
            ck = hx(k)
            for ma, mb in BRANCH_PAIRS:
                div = find_first_divergence(by_mode[ma][ck], by_mode[mb][ck])
                if div is None:
                    continue
                t_star, prefix, ca, cb, sh = div
                # Continue with fixed display `ma` from BOTH branches!
                items.append(dict(
                    key_idx=idx_k, pair=f"{ma}_{mb}", cont_mode=ma,
                    t_star=t_star, prefix=prefix, cmd_a=ca, cmd_b=cb, state_hash=sh,
                ))
        print(f"[924-branch] {m} {o} {v}: found {len(items)} divergent pairs across {len(BRANCH_PAIRS)} view pairs", flush=True)

        if feed:
            rebuilt = collect_branch(world, keys, items, system, tr, generate)
            with (p / "branches.jsonl").open("x") as f:
                for rec in rebuilt:
                    f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            seal = dict(
                args=vars(a), job=job, sig=sig, code=code, env=sha(p / "environment.json"),
                device=device, n_pairs=len(items), branches=sha(p / "branches.jsonl"),
                seconds=round(time.monotonic() - t0, 2),
            )
            print("sealed", put(p / "sealed.json", seal), flush=True)
            return

        # CPU verify: replay every single saved command sequence in ALFWorld!
        saved = [json.loads(line) for line in (p / "branches.jsonl").open()]
        assert len(saved) == 2 * len(items)
        # Replay via recorded generator on the non-forced steps!
        idx_map = {}
        # Verify chunk by chunk matching collect_branch exact slots
        out_rows = []
        for off in range(0, len(items), 12):
            chunk = items[off:off + 12]
            saved_chunk = saved[2 * off:2 * (off + len(chunk))]
            # Build step-indexed lookup of saved continuation reader outputs per slot
            slot_step_rec = {}
            for slot, sc in enumerate(saved_chunk):
                for entry in sc["path"]:
                    if not entry["forced"]:
                        slot_step_rec[(slot, entry["t"])] = entry["reader"]

            def rec_call(batch, t_loop):
                res = {}
                for slot, (q, cap) in batch.items():
                    r_saved = slot_step_rec[(slot, t_loop)]
                    txt = validation.check(tr, q, r_saved, cap)
                    res[slot] = (r_saved, txt)
                return res

            rebuilt = collect_branch(world, keys, chunk, system, tr, rec_call)
            assert hx(rebuilt) == hx(saved_chunk), f"Branch replay mismatch in chunk {off}"
            for rec in rebuilt:
                out_rows.append({k: v_val for k, v_val in rec.items() if k != "path"})

    tr.check()
    d = branch_dest(m, o, v)
    d.mkdir(exist_ok=False, parents=True)
    ep_path = d / "branches.csv"
    with ep_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    # Summary by pair: win rate side 0 vs side 1
    by_p = {}
    for pair_name in sorted({r["pair"] for r in out_rows}):
        s0 = [r for r in out_rows if r["pair"] == pair_name and r["side"] == 0]
        s1 = [r for r in out_rows if r["pair"] == pair_name and r["side"] == 1]
        by_p[pair_name] = dict(
            n=len(s0),
            win_a=round(100.0 * float(np.mean([r["win"] for r in s0])), 2),
            win_b=round(100.0 * float(np.mean([r["win"] for r in s1])), 2),
            steps_a=round(float(np.mean([r["steps"] for r in s0])), 2),
            steps_b=round(float(np.mean([r["steps"] for r in s1])), 2),
        )
    print(f"[924-branch] CERTIFIED {m} {o} {v}: {by_p}", flush=True)
    put(d / "checked.json", dict(
        gpu=job, cpu=slurm, original=sha(p / "sealed.json"),
        data=sha(ep_path), summary=by_p, n_rows=len(out_rows),
    ))


if __name__ == "__main__":
    os.umask(0o077)
    mode, *rest = sys.argv[1:]
    if mode == "rollout":
        run_rollout(*rest)
    elif mode == "verify_rollout":
        job, m, o, v, reg = rest
        run_rollout(m, o, v, reg, job=job)
    elif mode == "branch":
        run_branch(*rest)
    elif mode == "verify_branch":
        job, m, o, v = rest
        run_branch(m, o, v, job=job)
    elif mode == "suite":
        # Run all 4 controlled regimes + exact first-divergence branching in one GPU allocation!
        m, o, v = rest
        for reg in ("std_r0", "std_r2", "red_r2", "red_full"):
            run_rollout(m, o, v, reg)
        run_branch(m, o, v)
    elif mode == "verify_suite":
        job, m, o, v = rest
        for reg in ("std_r0", "std_r2", "red_r2", "red_full"):
            run_rollout(m, o, v, reg, job=job)
        run_branch(m, o, v, job=job)
    else:
        raise SystemExit(f"Unknown mode: {mode}")
