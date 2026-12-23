"""Studies 928 & 932: Learning Regimes (SFT-T, SFT-U, Self-Distillation L->D, On-Policy Outcome-RL/GRPO)
vs. Frozen Best-of-k Inference Search (k in {1, 4, 16}) on 100%-non-empty multi-parameter APIGen tools.
"""
import sqlite3
import collections, json, math, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import apigen921 as ap
import calibrate916 as cal916
import schoollm as core
from couple833 import t, gen

OUT = ROOT / "results/program/928"
VIEWS = ("D", "F", "R", "L")


def sample_batch(r, prompts, n_samples=4, temp=0.7, top_p=0.95, max_new=96, bs=64, seed=0):
    """Batched stochastic sampling: returns list of lists [n_prompts][n_samples] of (text, n_out_toks)."""
    import torch
    tok = r.tok
    old_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Expand prompts x n_samples for maximum GPU batch efficiency
    flat_prompts = []
    owners = []
    for i, p in enumerate(prompts):
        ids = tok.encode(gen.chat(tok, p), add_special_tokens=False)
        for _ in range(n_samples):
            flat_prompts.append(ids)
            owners.append(i)

    order = sorted(range(len(flat_prompts)), key=lambda idx: len(flat_prompts[idx]))
    flat_out = [None] * len(flat_prompts)
    with torch.inference_mode():
        for off in range(0, len(order), bs):
            idxs = order[off:off + bs]
            chunk = [flat_prompts[u] for u in idxs]
            ml = max(len(s) for s in chunk)
            inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(chunk), ml), dtype=torch.long, device="cuda")
            for bi, s in enumerate(chunk):
                inp[bi, ml - len(s):] = torch.tensor(s, dtype=torch.long, device="cuda")
                att[bi, ml - len(s):] = 1
            out = r.net.generate(
                input_ids=inp, attention_mask=att, max_new_tokens=max_new,
                do_sample=True, temperature=temp, top_p=top_p, use_cache=True,
                pad_token_id=pad_id, eos_token_id=eos_id,
            )
            for bi, u in enumerate(idxs):
                nt = out[bi, ml:].tolist()
                if eos_id in nt:
                    nt = nt[:nt.index(eos_id)]
                txt = tok.decode(nt, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                flat_out[u] = (txt, len(nt))
    tok.padding_side = old_side

    grouped = [[] for _ in range(len(prompts))]
    for u, (txt, ntok) in enumerate(flat_out):
        grouped[owners[u]].append((txt, ntok))
    return grouped


def seq_token_logprobs(r, p_ids, r_ids, with_grad=True):
    """Exact per-token log-probabilities for target response `r_ids` given prompt `p_ids`."""
    import torch
    full = p_ids + r_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device="cuda")
    tgt = torch.tensor(r_ids, dtype=torch.long, device="cuda")
    start = len(p_ids) - 1
    ctx = torch.enable_grad() if with_grad else torch.inference_mode()
    with ctx:
        h = r.decoder(input_ids=inp, use_cache=False, return_dict=True).last_hidden_state
        logits = r.net.get_base_model().lm_head(h[0, start:start + len(r_ids)]).float()
        lp = torch.nn.functional.log_softmax(logits, dim=-1)
        tok_lp = lp[torch.arange(len(r_ids), device="cuda"), tgt]
    return tok_lp


def train_grpo_rl(r, bench, seed_i, lr=5e-5, beta_kl=0.05, epochs=2, g_size=4):
    """On-policy Outcome-Reward GRPO/REINFORCE with exact binary verifier + frozen-parent KL anchor.
    Samples G=4 rollouts per (wave1 request x {D, L}) = 768 x 4 = 3,072 trajectories.
    """
    import torch
    t0 = time.monotonic()
    tok = r.tok
    w1_items = bench["wave1"]
    rl_views = ("D", "L")
    prompts, items_rep, views_rep = [], [], []
    for x in w1_items:
        for vw in rl_views:
            prompts.append(ap.render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]))
            items_rep.append(x)
            views_rep.append(vw)

    r.net.eval()
    rollouts = sample_batch(r, prompts, n_samples=g_size, temp=0.7, top_p=0.95, max_new=96, bs=96, seed=seed_i + 9280)
    tot_rollouts = len(prompts) * g_size
    tot_gen_toks = sum(nt for grp in rollouts for _, nt in grp)

    # Grade all trajectories with exact binary verifier & build mixed-reward GRPO records!
    n_all0, n_mixed, n_all1, tot_pos = 0, 0, 0, 0
    examples = []  # (p_ids, r_ids, advantage, ref_tok_lp_cpu)
    for i, grp in enumerate(rollouts):
        x = items_rep[i]
        rewards = [ap.grade_text(txt, x)["joint"] for txt, _ in grp]
        s_r = sum(rewards)
        tot_pos += s_r
        if s_r == 0:
            n_all0 += 1
            continue
        if s_r == g_size:
            n_all1 += 1
            continue
        n_mixed += 1
        mean_r = float(np.mean(rewards))
        std_r = float(np.std(rewards)) + 1e-3
        p_ids = tok.encode(gen.chat(tok, prompts[i]), add_special_tokens=False)
        for (txt, _), rew in zip(grp, rewards):
            if not txt.strip():
                continue
            r_ids = tok.encode(txt, add_special_tokens=False) + [tok.eos_token_id]
            if len(r_ids) < 2 or len(p_ids) + len(r_ids) > 3500:
                continue
            adv = float(np.clip((rew - mean_r) / std_r, -2.0, 2.0))
            ref_lp = seq_token_logprobs(r, p_ids, r_ids, with_grad=False).detach().cpu()
            examples.append((p_ids, r_ids, adv, ref_lp))

    rl_stats = dict(
        total_prompts=len(prompts), g_size=g_size, total_rollouts=tot_rollouts,
        verifier_calls=tot_rollouts, gen_tokens=tot_gen_toks,
        mean_reward=round(tot_pos / max(tot_rollouts, 1), 4),
        groups_all0=n_all0, groups_mixed=n_mixed, groups_all1=n_all1,
        train_trajs=len(examples),
    )
    print(f"[928-RL] collected {rl_stats} in {time.monotonic()-t0:.1f}s", flush=True)
    if not examples:
        return rl_stats

    # Batched micro-accumulated GRPO policy-gradient update with exact per-token Schulman KL anchor!
    rng = np.random.default_rng(seed_i + 9281)
    bs_traj = 16
    order_all = []
    for ep in range(epochs):
        perm = rng.permutation(len(examples)).tolist()
        for off in range(0, len(perm), bs_traj):
            order_all.append(perm[off:off + bs_traj])

    r.opt = None
    r.opt = torch.optim.AdamW(r.params, lr=lr, weight_decay=0.01, fused=True)
    r.net.train()
    n_steps = len(order_all)
    pg_losses, kl_vals = [], []
    for step_i, idxs in enumerate(order_all):
        cur_lr = core.adjust(step_i, n_steps, lr)
        for h in r.opt.param_groups:
            h["lr"] = cur_lr
        r.opt.zero_grad(set_to_none=True)
        step_pg, step_kl = 0.0, 0.0
        scale = 1.0 / len(idxs)
        for u in idxs:
            p_ids, r_ids, adv, ref_lp_cpu = examples[u]
            ref_lp = ref_lp_cpu.to("cuda")
            new_lp = seq_token_logprobs(r, p_ids, r_ids, with_grad=True)
            # Clipped importance ratio for stability on multi-epoch reuse (GRPO style, eps=0.2)
            diff = (new_lp - ref_lp).clamp(-10.0, 10.0)
            ratio = torch.exp(diff)
            surr1 = ratio * adv
            surr2 = ratio.clamp(0.8, 1.2) * adv
            pg = -torch.minimum(surr1, surr2).mean()
            # Unbiased non-negative KL(pi_new || pi_ref) = exp(ref - new) - (ref - new) - 1
            log_r_inv = (ref_lp - new_lp).clamp(-10.0, 10.0)
            kl = (torch.exp(log_r_inv) - log_r_inv - 1.0).mean()
            loss = (pg + beta_kl * kl) * scale
            loss.backward()
            step_pg += float(pg.detach()) * scale
            step_kl += float(kl.detach()) * scale
            del new_lp, ref_lp, diff, ratio, surr1, surr2, pg, kl, loss
        torch.nn.utils.clip_grad_norm_(r.params, 1.0, error_if_nonfinite=True)
        r.opt.step()
        pg_losses.append(step_pg)
        kl_vals.append(step_kl)
    r.opt.zero_grad(set_to_none=True)
    r.net.eval()
    rl_stats.update(
        steps=n_steps,
        mean_pg=round(float(np.mean(pg_losses)), 4),
        mean_kl=round(float(np.mean(kl_vals)), 5),
        end_kl=round(float(kl_vals[-1]), 5),
    )
    print(f"[928-RL] updated {n_steps} steps mean_kl={rl_stats['mean_kl']} {time.monotonic()-t0:.1f}s", flush=True)
    return rl_stats


def run_folder(m, seed, arm, job):
    return ROOT / "runs" / f"regime928_{m}_{seed}_{arm}_{job}"


def dest_dir(m, seed, arm):
    return OUT / m / str(seed) / arm


def run_gpu(m, seed, arm):
    import torch
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    assert m in ("olmo1", "olmo7") and arm in ("B", "X1")
    seed_i = int(seed)
    bench = ap.build_apigen_stream()
    tools = bench["tools"]

    d = run_folder(m, seed_i, arm, slurm)
    d.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    lr = 1e-4
    r = t.actor(m, d, seed_i, lr)

    # 1) Train exact 4-release continual APIGen parent (identical to apigen921)
    for st in range(4):
        inc = [x for x in bench["teach"] if x["at"] == st]
        arch_old = [x for x in bench["archive"] if x["at"] < st]
        rng_st = np.random.default_rng(seed_i * 10 + st)
        inc_pool = list(inc) * 2
        rng_st.shuffle(inc_pool)
        steps = []
        if st == 0:
            for off in range(0, len(inc_pool), 8):
                chunk = inc_pool[off:off + 8]
                batch = []
                for idx_c, x in enumerate(chunk):
                    vws = ("D", "L") if idx_c < 4 else ("F", "R")
                    for vw in vws:
                        pr = ap.render_prompt(x["q"], st, vw, bench, exclude_key=x["key"])
                        batch.append((f"st{st}_{x['key']}_{vw}", pr, x["call"], 1.0))
                steps.append(batch)
        else:
            pair_units = []
            for ps in range(st):
                grp = bench["releases"][ps]
                for p in range(4):
                    a_nm, b_nm = grp[2 * p], grp[2 * p + 1]
                    a_recs = [x for x in arch_old if x["action"] == a_nm]
                    b_recs = [x for x in arch_old if x["action"] == b_nm]
                    for rk in range(2):
                        pair_units.append((a_recs[rk], b_recs[rk]))
            n_steps_st = len(inc_pool) // 4
            old_cycle = []
            while len(old_cycle) < n_steps_st * 2:
                cp = list(pair_units)
                rng_st.shuffle(cp)
                old_cycle.extend(cp)
            occ = collections.Counter()
            for step_i in range(n_steps_st):
                batch = []
                for idx_c, x in enumerate(inc_pool[4 * step_i:4 * (step_i + 1)]):
                    vws = ("D", "L") if idx_c < 2 else ("F", "R")
                    for vw in vws:
                        pr = ap.render_prompt(x["q"], st, vw, bench, exclude_key=x["key"])
                        batch.append((f"st{st}_{x['key']}_{vw}", pr, x["call"], 1.0))
                for a_x, b_x in old_cycle[2 * step_i:2 * (step_i + 1)]:
                    if arm == "B":
                        s_a = 1 if occ[a_x["key"]] % 2 == 0 else -1
                    else:
                        s_a = bench["sign_X1"][a_x["action"]]
                    occ[a_x["key"]] += 1
                    for rec_x, s_val in ((a_x, s_a), (b_x, -s_a)):
                        vws = ("D", "L") if s_val == 1 else ("F", "R")
                        for vw in vws:
                            pr = ap.render_prompt(rec_x["q"], st, vw, bench, exclude_key=rec_x["key"])
                            batch.append((f"st{st}_{rec_x['key']}_{vw}", pr, rec_x["call"], 1.0))
                steps.append(batch)
        st_info = ap.train_steps(r, steps, lr)
        print(f"[928] parent {m} s={seed_i} {arm} stage={st} {st_info} {time.monotonic()-t0:.1f}s", flush=True)

    p_parent = d / "parent.safetensors"
    parent_sha = core.save(r, p_parent)

    dev_prompts = [ap.render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]) for x in bench["dev_eval"] for vw in VIEWS]
    arch_prompts = [ap.render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]) for x in bench["archive"] for vw in VIEWS]
    w1_prompts = [ap.render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]) for x in bench["wave1"] for vw in VIEWS]
    oracle_prefixes = [x["action"] + " {" for x in bench["dev_eval"] for _ in VIEWS]

    dev_lp, ar_lp, raw_gens, cross_gens = {}, {}, {}, {}

    def eval_and_cross(tag_name):
        dev_lp[tag_name] = ap.score_trie_32(r, dev_prompts, tools).reshape(256, 4, 32)
        ar_lp[tag_name] = ap.score_trie_32(r, arch_prompts, tools).reshape(64, 4, 32)
        raw_gens[tag_name] = ap.generate_batch(r, dev_prompts, max_new=96, bs=64)
        cross_gens[tag_name] = ap.generate_batch(r, dev_prompts, prefixes=oracle_prefixes, max_new=96, bs=64)
        print(f"[928] evaluated+crossed {tag_name} {time.monotonic()-t0:.1f}s", flush=True)

    # 2) Frozen baseline eval + Study 932 Frozen Best-of-16 Search on D & L!
    eval_and_cross("0")
    dev_D_pr = [ap.render_prompt(x["q"], 3, "D", bench, exclude_key=x["key"]) for x in bench["dev_eval"]]
    dev_L_pr = [ap.render_prompt(x["q"], 3, "L", bench, exclude_key=x["key"]) for x in bench["dev_eval"]]
    bok_D = sample_batch(r, dev_D_pr, n_samples=16, temp=0.7, top_p=0.95, max_new=96, bs=128, seed=seed_i + 9321)
    bok_L = sample_batch(r, dev_L_pr, n_samples=16, temp=0.7, top_p=0.95, max_new=96, bs=128, seed=seed_i + 9322)
    print(f"[932] sampled Frozen Best-of-16 on D & L ({time.monotonic()-t0:.1f}s)", flush=True)

    # 3) Collect Wave-1 greedy experience for SFT-T, SFT-U, and Self-Distill (L->D)
    w1_txts = ap.generate_batch(r, w1_prompts, max_new=96, bs=64)
    exp_w1 = dict(accept={}, action={})
    L_accepted = []
    for i, x in enumerate(bench["wave1"]):
        bits = [ap.grade_text(w1_txts[4 * i + vi], x)["joint"] for vi in range(4)]
        exp_w1["accept"][x["key"]] = bits
        if sum(bits) > 0:
            exp_w1["action"][x["key"]] = x["call"]
        if bits[3] == 1:  # Aided L succeeded!
            L_accepted.append((x, w1_txts[4 * i + 3]))

    bills = dict(
        w1_cov=len(exp_w1["action"]),
        w1_acc=sum(sum(b) for b in exp_w1["accept"].values()),
        w1_L_acc=len(L_accepted),
    )

    # 3a) SFT-T & SFT-U (exact same rule as apigen921)
    by_k = {x["key"]: x for x in bench["wave1"]}
    seq_w1 = sorted(exp_w1["action"], key=lambda k: ap.hx(["regime928_w1", seed_i, k]))
    blocks = [seq_w1[i:i + 4] for i in range(0, len(seq_w1), 4)]
    for rule, tag_name in (("T", "SFT_T"), ("U", "SFT_U")):
        core.loadweights(r, p_parent)
        batches = []
        for chunk in blocks:
            y_m = np.array([exp_w1["accept"][k] for k in chunk], dtype=float)
            w_m = ap.w879.allocation(y_m)[rule]
            batch = []
            for ci, k in enumerate(chunk):
                x = by_k[k]
                for vi, vw in enumerate(VIEWS):
                    wt = float(w_m[ci, vi])
                    if wt > 0:
                        pr = ap.render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"])
                        batch.append((f"{tag_name}_{k}_{vw}", pr, exp_w1["action"][k], wt))
            if batch:
                batches.append(batch)
        bills[tag_name] = dict(verifier_calls=1536, **ap.train_steps(r, batches, lr))
        eval_and_cross(tag_name)

    # 3b) Self-Distill (L -> D): teacher succeeds under aided L (384 verifier calls only!), student trained on unaided D!
    core.loadweights(r, p_parent)
    rng_sd = np.random.default_rng(seed_i + 9282)
    sd_pool = list(L_accepted)
    rng_sd.shuffle(sd_pool)
    # Use 2 epochs of batch-size 8 (matched step budget to SFT!)
    sd_batches = []
    for ep in range(2):
        rng_sd.shuffle(sd_pool)
        for off in range(0, len(sd_pool), 8):
            chunk = sd_pool[off:off + 8]
            batch = []
            for x, _ in chunk:
                pr_D = ap.render_prompt(x["q"], 3, "D", bench, exclude_key=x["key"])
                batch.append((f"sdD_{x['key']}", pr_D, x["call"], 1.0))
            sd_batches.append(batch)
    bills["SD_LD"] = dict(verifier_calls=384, n_targets=len(L_accepted), **ap.train_steps(r, sd_batches, lr))
    eval_and_cross("SD_LD")

    # 3c) Self-Distill (L -> DFRL): teacher succeeds under aided L (384 verifier calls!), distilled uniformly to all 4 displays!
    core.loadweights(r, p_parent)
    sd4_batches = []
    rng_sd2 = np.random.default_rng(seed_i + 9283)
    sd4_pool = list(L_accepted)
    rng_sd2.shuffle(sd4_pool)
    for off in range(0, len(sd4_pool), 4):
        chunk = sd4_pool[off:off + 4]
        batch = []
        for x, _ in chunk:
            for vw in VIEWS:
                pr_v = ap.render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"])
                batch.append((f"sd4_{x['key']}_{vw}", pr_v, x["call"], 0.25))
        sd4_batches.append(batch)
    bills["SD_L4"] = dict(verifier_calls=384, n_targets=len(L_accepted), **ap.train_steps(r, sd4_batches, lr))
    eval_and_cross("SD_L4")

    # 4) Outcome-RL (On-Policy GRPO with exact binary verifier on BOTH successes AND failures + KL anchor!)
    core.loadweights(r, p_parent)
    bills["RL_GRPO"] = train_grpo_rl(r, bench, seed_i, lr=5e-5, beta_kl=0.05, epochs=2, g_size=4)
    eval_and_cross("RL_GRPO")

    # Save compact outputs
    npz_d = {}
    for tg in dev_lp:
        npz_d[f"dev_{tg}"] = dev_lp[tg].astype(np.float32)
        npz_d[f"arch_{tg}"] = ar_lp[tg].astype(np.float32)
    np.savez_compressed(d / "logp.npz", **npz_d)
    (d / "outputs.json").write_text(json.dumps(dict(
        raw=raw_gens, cross=cross_gens, bok_D=bok_D, bok_L=bok_L,
    ), separators=(",", ":")) + "\n")
    seal = dict(
        model=m, seed=seed_i, arm=arm, job=slurm, gpu=torch.cuda.get_device_name(0),
        code_sha=ap.sha_file(Path(__file__)), pre_sha=ap.sha_file(ROOT / "notes/928_pre.md"),
        parent_sha=parent_sha, bills=bills,
        logp_sha=ap.sha_file(d / "logp.npz"), out_sha=ap.sha_file(d / "outputs.json"),
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[928] SEALED {m} s={seed_i} {arm} in {seal['elapsed_sec']}s", flush=True)


def run_verify(job, m, seed, arm):
    seed_i = int(seed)
    d = run_folder(m, seed_i, arm, job)
    seal = ap.load_json(d / "sealed.json")
    assert seal["job"] == job and seal["logp_sha"] == ap.sha_file(d / "logp.npz") and seal["out_sha"] == ap.sha_file(d / "outputs.json")
    bench = ap.build_apigen_stream()
    tools = bench["tools"]
    tool_idx = {nm: i for i, nm in enumerate(tools)}
    y_true = np.array([tool_idx[x["action"]] for x in bench["dev_eval"]], dtype=np.int64)
    novel_m = np.array([bool(x["novel_strict"]) for x in bench["dev_eval"]], dtype=bool)
    seen_m = ~novel_m
    v_signs = np.array([1.0, -1.0, -1.0, 1.0])
    q_assign = np.array([bench["sign_X1"][x["action"]] if arm == "X1" else 0 for x in bench["dev_eval"]], dtype=int)

    z = np.load(d / "logp.npz")
    out = ap.load_json(d / "outputs.json")

    tags = ["0", "SFT_T", "SFT_U", "SD_LD", "SD_L4", "RL_GRPO"]
    raw_sum, E_gpu, S_sel = {}, {}, {}
    for tg in tags:
        jm = np.zeros((256, 4), dtype=float)
        em = np.zeros((256, 4), dtype=float)
        for i, x in enumerate(bench["dev_eval"]):
            for vi in range(4):
                jm[i, vi] = ap.grade_text(out["raw"][tg][4 * i + vi], x)["joint"]
                em[i, vi] = ap.grade_text(out["cross"][tg][4 * i + vi], x)["joint"]
        E_gpu[tg] = em
        dlp = z[f"dev_{tg}"].astype(np.float64)
        alp = z[f"arch_{tg}"].astype(np.float64)
        u_ap = np.stack([cal916.fit_prior(alp[:, vi, :])[0] for vi in range(4)], axis=0)
        S_sel[tg, "raw_name"] = (dlp.argmax(-1) == y_true[:, None]).astype(float)
        S_sel[tg, "arch_prior"] = ((dlp + u_ap[None, :, :]).argmax(-1) == y_true[:, None]).astype(float)
        h_v = (jm @ v_signs) / 2.0
        raw_sum[tg] = dict(
            all=round(100.0 * float(jm.mean()), 2),
            D=round(100.0 * float(jm[:, 0].mean()), 2),
            F=round(100.0 * float(jm[:, 1].mean()), 2),
            R=round(100.0 * float(jm[:, 2].mean()), 2),
            L=round(100.0 * float(jm[:, 3].mean()), 2),
            D_novel=round(100.0 * float(jm[novel_m, 0].mean()), 2),
            D_seen=round(100.0 * float(jm[seen_m, 0].mean()), 2),
            all_novel=round(100.0 * float(jm[novel_m].mean()), 2),
            assigned_gap=round(100.0 * float((h_v[q_assign != 0] * q_assign[q_assign != 0]).mean()), 2) if (q_assign != 0).any() else 0.0,
        )

    # Crossed selector/executor decompositions vs parent 0
    cross_sum = {}
    for tg in tags[1:]:
        for sr in ("raw_name", "arch_prior"):
            for vw_nm, vw_sl in (("all", slice(0, 4)), ("D", slice(0, 1))):
                for sub_nm, mask in (("all_nonempty", np.ones(256, dtype=bool)), ("strict_novel", novel_m), ("seen_nonempty", seen_m)):
                    v00 = 100.0 * float((S_sel["0", sr] * E_gpu["0"])[mask, vw_sl].mean())
                    v10 = 100.0 * float((S_sel[tg, sr] * E_gpu["0"])[mask, vw_sl].mean())
                    v01 = 100.0 * float((S_sel["0", sr] * E_gpu[tg])[mask, vw_sl].mean())
                    v11 = 100.0 * float((S_sel[tg, sr] * E_gpu[tg])[mask, vw_sl].mean())
                    cross_sum[f"{tg}_{sr}_{vw_nm}_{sub_nm}"] = dict(
                        v00=round(v00, 2), v10=round(v10, 2), v01=round(v01, 2), v11=round(v11, 2),
                        gain=round(v11 - v00, 2),
                        sel=round(0.5 * ((v10 - v00) + (v11 - v01)), 2),
                        exec=round(0.5 * ((v01 - v00) + (v11 - v10)), 2),
                        inter=round(v11 - v10 - v01 + v00, 2),
                    )

    # Study 932: Frozen Best-of-k (k=1, 4, 16) on D and L with exact verifier/token accounting!
    bok_sum = {}
    for vw_nm, grp_list in (("D", out["bok_D"]), ("L", out["bok_L"])):
        mat_ok = np.zeros((256, 16), dtype=int)
        mat_tok = np.zeros((256, 16), dtype=int)
        for i, x in enumerate(bench["dev_eval"]):
            for ki in range(16):
                txt, nt = grp_list[i][ki]
                mat_ok[i, ki] = ap.grade_text(txt, x)["joint"]
                mat_tok[i, ki] = nt
        for k_val in (1, 4, 16):
            solved = (mat_ok[:, :k_val].sum(axis=1) > 0).astype(float)
            # Early-stop verifier calls & tokens (stop at first verified pass within k!)
            calls_used, toks_used = [], []
            for i in range(256):
                hits = np.where(mat_ok[i, :k_val] == 1)[0]
                stop_at = int(hits[0]) + 1 if len(hits) > 0 else k_val
                calls_used.append(stop_at)
                toks_used.append(int(mat_tok[i, :stop_at].sum()))
            bok_sum[f"{vw_nm}_k{k_val}"] = dict(
                all=round(100.0 * float(solved.mean()), 2),
                strict_novel=round(100.0 * float(solved[novel_m].mean()), 2),
                seen_nonempty=round(100.0 * float(solved[seen_m].mean()), 2),
                mean_verifier_calls=round(float(np.mean(calls_used)), 2),
                mean_gen_tokens=round(float(np.mean(toks_used)), 1),
            )

    out_d = dest_dir(m, seed_i, arm)
    out_d.mkdir(exist_ok=False, parents=True)
    p_sum = out_d / "summary.json"
    p_sum.write_text(json.dumps(dict(
        model=m, seed=seed_i, arm=arm, bills=seal["bills"],
        raw=raw_sum, cross=cross_sum, best_of_k=bok_sum,
    ), indent=2, sort_keys=True) + "\n")
    (out_d / "checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=ap.sha_file(d / "sealed.json"), summary=ap.sha_file(p_sum),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[928-v] CERTIFIED {m} s={seed_i} {arm}:", flush=True)
    for tg in tags:
        r_t = raw_sum[tg]
        print(f"  {tg:8s} | all={r_t['all']:5.2f} D={r_t['D']:5.2f} (nov={r_t['D_novel']:5.2f} seen={r_t['D_seen']:5.2f}) L={r_t['L']:5.2f} gap={r_t['assigned_gap']:+5.2f}", flush=True)
    print("  Best-of-k (Frozen):", {k: v["all"] for k, v in bok_sum.items()}, flush=True)
    for tg in tags[1:]:
        c = cross_sum[f"{tg}_arch_prior_D_strict_novel"]
        print(f"  {tg:8s} arch D strict_novel: 00={c['v00']} 01={c['v01']} 11={c['v11']} | gain={c['gain']:+.2f} sel={c['sel']:+.2f} exec={c['exec']:+.2f}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cmd, *rest = sys.argv[1:]
    if cmd == "run":
        run_gpu(*rest)
    elif cmd == "verify":
        run_verify(*rest)
    else:
        raise SystemExit("Usage: run MODEL SEED ARM | verify GPU_JOB MODEL SEED ARM")
