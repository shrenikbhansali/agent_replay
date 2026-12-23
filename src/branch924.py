"""Study 924 (Fixed Full-Continuation Counterfactual Branching):
Replays shared ALFWorld prefix up to exact first divergent step t_star between two views (D_F, D_R, L_R),
verifies exact state hash, applies cmd_a vs cmd_b, and then rolls out BOTH resulting states TO COMPLETION
(up to env.LIMIT['home'] steps) using the IDENTICAL continuation display `cont_mode`!
Writes cleanly to runs/branch924_* and results/program/924/branch_full/ (separate from recover924.py).
"""
import sqlite3
import csv, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import recover924 as r924
from recover924 import (
    hx, sha, put, load, env, render, fit, training, actor, validation,
    FixedSize, literal, cfg, inputs_sig, load_888_paths, find_first_divergence, BRANCH_PAIRS,
)

OUT = ROOT / "results/program/924/branch_full"


def b_folder(m, o, v, j):
    return ROOT / "runs" / f"branch924_{m}_{o}_{v}_{j}"


def b_dest(m, o, v):
    return OUT / m / o / v


def collect_branch_full(world, keys, items, system, tr, call):
    """Exact full-continuation counterfactual branching from shared state at t_star."""
    domain = "home"
    limit_steps = env.LIMIT[domain]
    results = []
    for off in range(0, len(items), 12):
        chunk = items[off:off + 12]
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

        # 1) Replay shared prefix + forced divergent command at t_star
        max_pre = max(it["t_star"] for it in chunk)
        for t in range(max_pre + 1):
            cmds = {}
            for slot, (it, side, bcmd) in enumerate(meta_slots):
                if t < it["t_star"]:
                    cmds[slot] = it["prefix"][t]
                elif t == it["t_star"]:
                    assert hx(views[slot]) == it["state_hash"], f"Prefix hash mismatch at t={t}"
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

        # 2) Roll out ALL non-terminal slots TO COMPLETION under identical continuation policy `cont_mode`!
        for step_k in range(limit_steps):
            batch = {}
            audit = {}
            for slot, (it, side, _) in enumerate(meta_slots):
                cur_t = len(logs[slot])
                if views[slot]["end"] or cur_t >= limit_steps:
                    continue
                cmode = it["cont_mode"]
                args, info = system.request(tr, qs[slot], views[slot], seen[slot])
                q = render.show(*args, cmode)
                batch[slot] = q, env.limit(domain, views[slot])
                audit[slot] = dict(t=cur_t, forced=0, before=hx(views[slot]), features=info)
            if not batch:
                break
            responses = call(batch, step_k)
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


def run(m, o, v, job=None):
    a = cfg(m, o, v)
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    feed = job is None
    sig, wt = inputs_sig(a)
    by_mode, proofs888 = load_888_paths(a)
    sig["proofs888"] = proofs888
    sig["branch924"] = sha(Path(__file__))

    if feed:
        import torch
        job = slurm
        p = b_folder(m, o, v, job)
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
        p = b_folder(m, o, v, job)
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
                items.append(dict(
                    key_idx=idx_k, pair=f"{ma}_{mb}", cont_mode=ma,
                    t_star=t_star, prefix=prefix, cmd_a=ca, cmd_b=cb, state_hash=sh,
                ))
        print(f"[924-branch-full] {m} {o} {v}: {len(items)} divergent pairs", flush=True)

        if feed:
            rebuilt = collect_branch_full(world, keys, items, system, tr, generate)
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

        saved = [json.loads(line) for line in (p / "branches.jsonl").open()]
        assert len(saved) == 2 * len(items)
        out_rows = []
        for off in range(0, len(items), 12):
            chunk = items[off:off + 12]
            saved_chunk = saved[2 * off:2 * (off + len(chunk))]
            # Build per-slot ordered list of non-forced reader outputs (indexed by step_k!)
            slot_lists = {}
            for slot, sc in enumerate(saved_chunk):
                slot_lists[slot] = [entry["reader"] for entry in sc["path"] if not entry["forced"]]

            def rec_call(batch, step_k):
                res = {}
                for slot, (q, cap) in batch.items():
                    r_saved = slot_lists[slot][step_k]
                    txt = validation.check(tr, q, r_saved, cap)
                    res[slot] = (r_saved, txt)
                return res

            rebuilt = collect_branch_full(world, keys, chunk, system, tr, rec_call)
            assert hx(rebuilt) == hx(saved_chunk), f"Branch replay mismatch in chunk {off}"
            for rec in rebuilt:
                out_rows.append({k: v_val for k, v_val in rec.items() if k != "path"})

    tr.check()
    d = b_dest(m, o, v)
    d.mkdir(exist_ok=False, parents=True)
    ep_path = d / "branches.csv"
    with ep_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    by_p = {}
    for pair_name in sorted({r["pair"] for r in out_rows}):
        s0 = [r for r in out_rows if r["pair"] == pair_name and r["side"] == 0]
        s1 = [r for r in out_rows if r["pair"] == pair_name and r["side"] == 1]
        # Paired counterfactual outcomes: A wins/B loses, B wins/A loses, both win, both lose!
        a_only = sum(1 for a_r, b_r in zip(s0, s1) if a_r["win"] == 1 and b_r["win"] == 0)
        b_only = sum(1 for a_r, b_r in zip(s0, s1) if a_r["win"] == 0 and b_r["win"] == 1)
        both_w = sum(1 for a_r, b_r in zip(s0, s1) if a_r["win"] == 1 and b_r["win"] == 1)
        by_p[pair_name] = dict(
            n=len(s0),
            win_a=round(100.0 * float(np.mean([r["win"] for r in s0])), 2),
            win_b=round(100.0 * float(np.mean([r["win"] for r in s1])), 2),
            diff_ab=round(100.0 * float(np.mean([r["win"] for r in s0]) - np.mean([r["win"] for r in s1])), 2),
            a_only=a_only, b_only=b_only, both_win=both_w,
            steps_a=round(float(np.mean([r["steps"] for r in s0])), 2),
            steps_b=round(float(np.mean([r["steps"] for r in s1])), 2),
            post_steps_a=round(float(np.mean([r["post_steps"] for r in s0])), 2),
            post_steps_b=round(float(np.mean([r["post_steps"] for r in s1])), 2),
            post_toks_a=round(float(np.mean([r["post_tokens"] for r in s0])), 1),
            post_toks_b=round(float(np.mean([r["post_tokens"] for r in s1])), 1),
        )
    print(f"[924-branch-full] CERTIFIED {m} {o} {v}: {by_p}", flush=True)
    put(d / "checked.json", dict(
        gpu=job, cpu=slurm, original=sha(p / "sealed.json"),
        data=sha(ep_path), summary=by_p, n_rows=len(out_rows),
    ))


if __name__ == "__main__":
    os.umask(0o077)
    mode, *rest = sys.argv[1:]
    if mode == "branch":
        run(*rest)
    elif mode == "verify":
        job, m, o, v = rest
        run(m, o, v, job=job)
    else:
        raise SystemExit("Usage: branch MODEL ORDER ARM | verify GPU_JOB MODEL ORDER ARM")
