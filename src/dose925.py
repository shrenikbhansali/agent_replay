"""Study 925b: Continuous replay-pairing dose curve (r in {0, .25, .50, .75, .90, 1.0})
and mid-dose reversal (rev_0.75) on matched-batch 4-display STE, measuring both exact
50-way trie log-odds slopes and unconstrained greedy exact calls.
"""
import sqlite3
import collections, csv, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import couple833 as base833
import serve834 as s834
import trie730 as trie
import input913 as in913
import probe916 as p916
import calibrate916 as cal916
import grade712 as syntax
from schoollm import save as save_adapter
from couple833 import hx, sha, put, load, t, gen, panel, design, VIEWS, PAIR, code

OUT = ROOT / "results/program/925b"
DOSES = ("0.00", "0.25", "0.50", "0.75", "0.90", "1.00", "rev0.75")


def u01(*keys):
    """Deterministic uniform draw in [0, 1) from SHA-256 hash, nested across doses r."""
    digest = hx(["dose925_u01", *keys])
    return int(digest[:12], 16) / float(16 ** 12)


def dispatch_dose(i, v, dose_tag, draw_seed):
    """Exact matched-batch 4/4/4/4 schedule identical to couple833 at introductions,
    with nested probabilistic orientation P(s = +sign) = (1 + r)/2 on earlier replay pairs.
    """
    assert v in ("X1", "Y1") and dose_tag in DOSES
    rev = (dose_tag == "rev0.75")
    r_val = 0.75 if rev else float(dose_tag)
    # In rev0.75: stages 1, 2 use +0.75; stage 3 reverses to -0.75!
    eff_r = (-r_val if (rev and i == 3) else r_val)
    p_pos = 0.5 * (1.0 + eff_r)

    steps = []
    occ = collections.Counter()
    tool_exp = collections.defaultdict(lambda: [0, 0])  # [n_DL, n_FR]
    for j, (intro, oldpairs) in enumerate(base833.units(i)):
        rows = []
        for a, b in intro:
            s = base833.sign("at-intro", a)
            rows.extend([(a, s), (b, -s)])
        for stage, pair, member, fixed, left, right in oldpairs:
            u = (stage, pair, member)
            if fixed:
                s = base833.sign("balanced", i, left) * ((-1) ** occ[u])
            else:
                target_s = design.sign(v, stage, pair)
                # Nested draw shared across all doses r (so increasing r flips strictly monotonically!)
                draw = u01(draw_seed, i, stage, pair, member, occ[u])
                s = target_s if draw < p_pos else -target_s
                tool_exp[f"{stage}:{pair}:{member}:L"][0 if s == 1 else 1] += 1
                tool_exp[f"{stage}:{pair}:{member}:R"][0 if -s == 1 else 1] += 1
            occ[u] += 1
            rows.extend([(left, s), (right, -s)])
        assert len(rows) == 8 and sum(p for _, p in rows) == 0
        rows = sorted(rows, key=lambda p: hx(["slot833", i, j, p[0]]))
        slots, out = [], []
        for k, s in rows:
            views = PAIR[s]
            if base833.sign("flip", i, j, k) == 1:
                views = views[::-1]
            for z, h in enumerate(views):
                slots.append(hx([i, j, k, z]))
                out.append((k, h))
        assert len(set(slots)) == 16
        steps.append([out[k] for k in sorted(range(len(out)), key=slots.__getitem__)])
    assert [len(set(k for k, _ in g)) for g in steps] == [8] * len(steps)
    # Verify exact 4/4/4/4 batch display counts!
    for g in steps:
        c = collections.Counter(h for _, h in g)
        assert set(c) == set(VIEWS) and set(c.values()) == {4}
    return steps, dict(tool_exp)


def run_folder(m, seed, v, dose_tag, job):
    return ROOT / "runs" / f"dose925_{m}_{seed}_{v}_{dose_tag}_{job}"


def dest_dir(m, seed, v, dose_tag):
    return OUT / m / str(seed) / v / dose_tag


def run_train(m, seed, v, dose_tag):
    import torch
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    assert m in ("olmo1", "olmo7") and v in ("X1", "Y1") and dose_tag in DOSES
    seed_i = int(seed)
    d = run_folder(m, seed_i, v, dose_tag, slurm)
    d.mkdir(exist_ok=False, parents=True)

    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a = s834.config(m, "0", v)
    a.seed = seed_i
    r = t.actor(m, d, a.seed, a.lr)
    tr = panel.FixedSize(r.tok)

    # Train 4 stages identically to serve834, using dispatch_dose!
    realized = collections.defaultdict(lambda: [0, 0])  # per-API [n_DL, n_FR] across stages 1..3
    stage_bills = []
    policies = design.assignments(v)
    for i in range(4):
        idx, table = base833.cache(tr, i)
        rows_i, _ = dispatch_dose(i, v, dose_tag, draw_seed=seed_i)
        steps_i = [[code(k, h) for k, h in g] for g in rows_i]
        # Track realized per-tool exposure on earlier tools
        if i > 0:
            for g in rows_i:
                seen_k = {}
                for k, h in g:
                    seen_k.setdefault(k, []).append(h)
                for k, hs in seen_k.items():
                    if idx[k]["at"] < i:
                        api = idx[k]["action"]
                        s_val = 1 if "D" in hs else -1
                        realized[api][0 if s_val == 1 else 1] += 1
        r.opt = None
        r.opt = torch.optim.AdamW(r.params, lr=a.lr, weight_decay=0.01, fused=True)
        r.net.train()
        trace = t.learn(r, table, steps_i, a)
        r.opt.zero_grad(set_to_none=True)
        r.net.eval()
        stage_bills.append(dict(stage=i, steps=len(steps_i), loss_end=round(float(trace[-1]["loss"]), 4)))
        print(f"[925b] trained {m} s={seed_i} {v} r={dose_tag} stage={i} steps={len(steps_i)} {time.monotonic()-t0:.1f}s", flush=True)

    # Save final adapter
    wt_sha = save_adapter(r, d / "final.safetensors")

    # 1) Exact 50-way trie log-probabilities on all 3,200 dev + 412 archive/blank prompts
    seq_dev, tails, grp_dev, meta_dev = in913.inputs(tr, m, "A")
    seq_ar, tails_ar, grp_ar, meta_ar = p916.arch_inputs(tr, m, "A")
    assert tails == tails_ar
    layout = trie.program(tails, meta_dev["edges"])
    with torch.inference_mode():
        dev_sc = torch.full((len(seq_dev), 50), float("nan"), device="cuda", dtype=torch.float32)
        for gi, b in enumerate(grp_dev):
            dev_sc[b] = trie.compute(r, [seq_dev[k] for k in b], layout, prove=(gi == 0))
        ar_sc = torch.full((len(seq_ar), 50), float("nan"), device="cuda", dtype=torch.float32)
        for gi, b in enumerate(grp_ar):
            ar_sc[b] = trie.compute(r, [seq_ar[k] for k in b], layout, prove=False)
        dev_lp = dev_sc.cpu().numpy().reshape(800, 4, 50)
        ar_lp = ar_sc.cpu().numpy()[:400].reshape(100, 4, 50)
        bl_lp = ar_sc.cpu().numpy()[400:].reshape(3, 4, 50)
    assert np.isfinite(dev_lp).all() and np.isfinite(ar_lp).all()
    print(f"[925b] scored trie {m} s={seed_i} {v} r={dose_tag} {time.monotonic()-t0:.1f}s", flush=True)

    # 2) Free greedy generation on all 800 x 4 = 3,200 dev prompts (reusing serve834's exact questions!)
    msgs_all, routes_all = s834.src.questions(a, 3)
    out_gen = gen.greedy(r, msgs_all, cap=160, budget=32768)
    decoded = {}
    for k_m, msg in msgs_all.items():
        x_g = out_gen[k_m]
        ans = gen.check(tr, msg, x_g, 160)
        stop = (x_g["seq"][-1] == tr.eos_token_id)
        interior = x_g["seq"][:-1] if stop else x_g["seq"]
        plain = tr.decode(interior, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        decoded[k_m] = dict(text=plain, inputs=x_g["tokens"], outputs=len(x_g["seq"]),
                            digest=x_g["digest"], stopped=stop, special=(plain != ans))
    tr.check()

    np.savez_compressed(d / "logp.npz", dev=dev_lp, arch=ar_lp, blank=bl_lp)
    (d / "calls.json").write_text(json.dumps(dict(proposals=decoded, routes=routes_all), separators=(",", ":")) + "\n")
    realized_out = {}
    for api, (ndl, nfr) in sorted(realized.items()):
        nm_h = hx(api)
        psign = policies[nm_h]["sign"] if nm_h in policies else 0
        tot = ndl + nfr
        r_obs = (ndl - nfr) / max(tot, 1) * psign if psign != 0 else 0.0
        realized_out[api] = dict(sign=psign, n_DL=ndl, n_FR=nfr, r_realized=round(r_obs, 4))

    seal = dict(
        model=m, seed=seed_i, arm=v, dose=dose_tag, job=slurm,
        gpu=torch.cuda.get_device_name(0),
        code_sha=sha(Path(__file__)), pre_sha=sha(ROOT / "notes/925_dose_pre.md"),
        adapter_sha=wt_sha, logp_sha=sha(d / "logp.npz"), calls_sha=sha(d / "calls.json"),
        stage_bills=stage_bills, realized=realized_out,
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[925b] SEALED {m} s={seed_i} {v} r={dose_tag} in {seal['elapsed_sec']}s", flush=True)


def run_verify(job, m, seed, v, dose_tag):
    seed_i = int(seed)
    d = run_folder(m, seed_i, v, dose_tag, job)
    seal = load(d / "sealed.json")
    assert (seal["model"], seal["seed"], seal["arm"], seal["dose"], seal["job"]) == (m, seed_i, v, dose_tag, job)
    assert seal["logp_sha"] == sha(d / "logp.npz") and seal["calls_sha"] == sha(d / "calls.json")
    assert seal["adapter_sha"] == sha(d / "final.safetensors")

    z = np.load(d / "logp.npz")
    dev_lp = z["dev"].astype(np.float64)    # (800, 4, 50)
    ar_lp = z["arch"].astype(np.float64)    # (100, 4, 50)
    bl_lp = z["blank"].astype(np.float64)   # (3, 4, 50)
    assert np.isfinite(dev_lp).all() and np.exp(dev_lp).sum(-1).max() <= 1.0002

    names = p916.src.menus.src.old.state(3)[0]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    truth_map = syntax.tape()
    keys = sorted(truth_map)
    assert len(keys) == 800
    y_true = np.array([name_to_idx[truth_map[k]["action"]] for k in keys], dtype=np.int64)
    policies = design.assignments(v)
    api_signs = np.array([policies[hx(nm)]["sign"] if hx(nm) in policies else 0 for nm in names], dtype=int)
    q_signs = api_signs[y_true]  # (800,) in {-1, 0, +1}
    v_signs = np.array([1, -1, -1, 1])

    # Grade free greedy exact calls
    raw_d = load(d / "calls.json")
    props, routes = raw_d["proposals"], raw_d["routes"]
    joint = np.zeros((800, 4), dtype=float)
    meth = np.zeros((800, 4), dtype=float)
    for i, k in enumerate(keys):
        for vi, vw in enumerate(VIEWS):
            _, sc = syntax.check(props[routes[k][vw]], truth_map[k])
            joint[i, vi] = sc["joint"]
            meth[i, vi] = sc["method"]

    # Compute familiar vs conflicting on the 36 paired tools (576 requests)
    paired_mask = (q_signs != 0)
    fam_mask = (q_signs[:, None] * v_signs[None, :]) > 0
    conf_mask = (q_signs[:, None] * v_signs[None, :]) < 0

    raw_fam_j = float(joint[paired_mask & fam_mask[:, 0:4].any(1)][:, :].mean())  # unused
    jf = float(joint[fam_mask].mean())
    jc = float(joint[conf_mask].mean())
    mf = float(meth[fam_mask].mean())
    mc = float(meth[conf_mask].mean())
    # Unaided D (vi=0): sign=+1 is familiar (DL), sign=-1 is conflicting (FR)
    jd_fam = float(joint[q_signs == 1, 0].mean())
    jd_conf = float(joint[q_signs == -1, 0].mean())

    # Trie tool selection: raw vs Arch-PMD vs Blank
    pred_raw = dev_lp.argmax(-1)
    u_arch = np.stack([cal916.fit_prior(ar_lp[:, vi, :])[0] for vi in range(4)], axis=0)  # (4, 50)
    pred_arch = (dev_lp + u_arch[None, :, :]).argmax(-1)
    u_blank = -bl_lp.mean(axis=0)
    pred_blank = (dev_lp + u_blank[None, :, :]).argmax(-1)

    def trie_gap(pred):
        ok = (pred == y_true[:, None]).astype(float)
        return (
            round(100.0 * float(ok[fam_mask].mean()), 2),
            round(100.0 * float(ok[conf_mask].mean()), 2),
            round(100.0 * float(ok[fam_mask].mean() - ok[conf_mask].mean()), 2),
            round(100.0 * float(ok.mean()), 2),
        )

    # Mean centered log-score shift along the interaction contrast z = ab = (+1, -1, -1, +1) * s_k!
    c_lp = dev_lp - dev_lp.mean(axis=-1, keepdims=True)  # (800, 4, 50)
    # Per-tool interaction log-score: mean_x [ (c_D - c_F - c_R + c_L)/4 ] * sign_k
    tool_int = (c_lp.mean(axis=0) * v_signs[:, None]).mean(axis=0)  # (50,)
    paired_idx = np.where(api_signs != 0)[0]
    signed_logscore = float(np.mean(tool_int[paired_idx] * api_signs[paired_idx]))
    # Same on Arch-PMD offset vector u_arch (recall u_arch cancels the display bias -> -u_arch IS the learned prior!)
    u_int = (-u_arch * v_signs[:, None]).mean(axis=0)
    signed_prior_offset = float(np.mean(u_int[paired_idx] * api_signs[paired_idx]))
    r_real_mean = float(np.mean([v_d["r_realized"] for v_d in seal["realized"].values() if v_d["sign"] != 0]))

    tr_r = trie_gap(pred_raw)
    tr_a = trie_gap(pred_arch)
    tr_b = trie_gap(pred_blank)
    rec = dict(
        model=m, seed=seed_i, arm=v, dose=dose_tag, r_realized=round(r_real_mean, 4),
        joint_fam=round(100.0 * jf, 2), joint_conf=round(100.0 * jc, 2),
        joint_gap=round(100.0 * (jf - jc), 2), joint_all=round(100.0 * float(joint.mean()), 2),
        joint_D_gap=round(100.0 * (jd_fam - jd_conf), 2),
        meth_gap=round(100.0 * (mf - mc), 2),
        trie_raw_gap=tr_r[2], trie_raw_all=tr_r[3],
        trie_arch_gap=tr_a[2], trie_arch_all=tr_a[3],
        trie_blank_gap=tr_b[2], trie_blank_all=tr_b[3],
        signed_logscore=round(signed_logscore, 4),
        signed_prior_offset=round(signed_prior_offset, 4),
    )
    out_d = dest_dir(m, seed_i, v, dose_tag)
    out_d.mkdir(exist_ok=False, parents=True)
    p_sum = out_d / "summary.json"
    p_sum.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    (out_d / "checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=sha(d / "sealed.json"), summary=sha(p_sum),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[925b-v] CERTIFIED {m} s={seed_i} {v} r={dose_tag:7s} (r_obs={r_real_mean:+.3f}): "
          f"joint_gap={rec['joint_gap']:+5.2f} (D:{rec['joint_D_gap']:+5.2f}) | "
          f"trie_raw={tr_r[2]:+5.2f} arch={tr_a[2]:+5.2f} | prior_off={signed_prior_offset:+.3f} nats", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    mode, *rest = sys.argv[1:]
    if mode == "train":
        run_train(*rest)
    elif mode == "verify":
        run_verify(*rest)
    elif mode == "sweep":
        # Run a list of doses sequentially in one GPU allocation: sweep MODEL SEED ARM d1,d2,...
        m, seed, v, dlist = rest
        for dt in dlist.split(","):
            run_train(m, seed, v, dt)
    elif mode == "verify_sweep":
        job, m, seed, v, dlist = rest
        for dt in dlist.split(","):
            run_verify(job, m, seed, v, dt)
    else:
        raise SystemExit("Usage: train|verify|sweep|verify_sweep ...")
