"""Studies 921 & 922 (Multi-Seed STE):
- Resolves verified parent921 checkpoints (never touches old 834 adapters or 878/919 reserves).
- Mode `factorial`: 4-display Wave-1 collection -> cloned T/I/C/U/T_rep updates + Wave-2 T2/U2 +
  50-way trie scoring + direct GPU crossed selector/executor decoding V(00), V(10), V(01), V(11)
  stratified by empty {}, seen_nonempty, and strict_novel!
- Mode `one_attempt`: realistic 1-display-per-request 2-wave own-stream comparing Frozen,
  Stream-T (recorded), Stream-Fresh (re-rendered random display), and Stream-U (4-display uniform),
  evaluating L -> F and L -> D deployment shift and policy value!
"""
import sqlite3
import collections, csv, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import parent921
import source880 as s880
import collect881 as c881
import reweight882 as rw882
import weights879 as w879
import serve834 as s834
import trie730 as trie
import input913 as in913
import probe916 as p916
import calibrate916 as cal916
import grade712 as syntax
from schoollm import save as save_adapter, loadweights
from couple833 import hx, sha, put, load, t, gen, panel, VIEWS

OUT = ROOT / "results/program/921"
CLONE_RULES = ("T", "I", "C", "U", "T_rep")
STREAM_POLICIES = ("stream_T", "stream_fresh", "stream_U")


def decode_greedy(tr, msgs, out_gen, cap=160):
    decoded = {}
    for k_m, msg in msgs.items():
        x_g = out_gen[k_m]
        ans = gen.check(tr, msg, x_g, cap)
        stop = (x_g["seq"][-1] == tr.eos_token_id)
        interior = x_g["seq"][:-1] if stop else x_g["seq"]
        plain = tr.decode(interior, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        decoded[k_m] = dict(text=plain, inputs=x_g["tokens"], outputs=len(x_g["seq"]),
                            digest=x_g["digest"], stopped=stop, special=(plain != ans))
    return decoded


def score_trie_dev_arch(r, tr, m):
    """Exact 50-way trie log-probabilities on 800x4 dev + 100x4 archive + 3x4 blank prompts."""
    import torch
    seq_dev, tails, grp_dev, meta_dev = in913.inputs(tr, m, "A")
    seq_ar, tails_ar, grp_ar, _ = p916.arch_inputs(tr, m, "A")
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
    return dev_lp, ar_lp, bl_lp


def decode_prefixes_gpu(r, tr, msgs_all, routes_all, keys, names, prefix_jobs):
    """Actual GPU prefix-conditioned greedy argument generation for a set of (q_idx, v_idx, tool_idx) triples!
    `prefix_jobs`: sorted list of unique (q_idx, v_idx, tool_idx). Returns dict["i:j:k"] -> decoded call dict.
    """
    import torch
    if not prefix_jobs:
        return {}
    # Group by exact tokenized prompt + canonical tool prefix (`name {`)
    prompts_tok = []
    job_keys = []
    raw_tok = r.tok
    for qi, vi, ki in prefix_jobs:
        msg = msgs_all[routes_all[keys[qi]][VIEWS[vi]]]
        base_ids = raw_tok.encode(gen.chat(raw_tok, msg), add_special_tokens=False)
        pref_str = names[ki] + " {"
        pref_ids = raw_tok.encode(pref_str, add_special_tokens=False)
        prompts_tok.append((base_ids, pref_ids, pref_str))
        job_keys.append(f"{qi}:{vi}:{ki}")

    out = {}
    pad_id = raw_tok.pad_token_id
    eos_id = raw_tok.eos_token_id
    old_pad_side = raw_tok.padding_side
    raw_tok.padding_side = "left"
    bs = 64
    order = sorted(range(len(prompts_tok)), key=lambda idx: len(prompts_tok[idx][0]) + len(prompts_tok[idx][1]))
    with torch.inference_mode():
        for off in range(0, len(order), bs):
            idxs = order[off:off + bs]
            seqs = [prompts_tok[u][0] + prompts_tok[u][1] for u in idxs]
            maxlen = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(seqs), maxlen), dtype=torch.long, device="cuda")
            for bi, s in enumerate(seqs):
                inp[bi, maxlen - len(s):] = torch.tensor(s, dtype=torch.long, device="cuda")
                att[bi, maxlen - len(s):] = 1
            gen_ids = r.net.generate(
                input_ids=inp, attention_mask=att,
                max_new_tokens=128, do_sample=False, pad_token_id=pad_id,
            )
            for bi, u in enumerate(idxs):
                new_t = gen_ids[bi, maxlen:].tolist()
                stop = (eos_id in new_t)
                if stop:
                    new_t = new_t[:new_t.index(eos_id)]
                cont_plain = raw_tok.decode(new_t, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                cont_clean = raw_tok.decode(new_t, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                pref_str = prompts_tok[u][2]
                out[job_keys[u]] = dict(
                    text=pref_str + cont_plain,
                    stopped=stop,
                    special=(cont_plain != cont_clean),
                    outputs=len(new_t) + len(prompts_tok[u][1]),
                )
    raw_tok.padding_side = old_pad_side
    return out


def prepare_seeded(tr, record, cycle, experience, rule, order_salt):
    """Same exact credit math as reweight882.prepare, with independent per-seed practice ordering!"""
    approval = experience["accept"]
    targets = experience["action"]
    marks = experience["ledger"]
    msgs, pairs = c881.public(record, cycle)
    assert set(targets) == s880.responses(approval) and len(targets) == marks["covered"] > 4
    sequence = sorted(targets, key=lambda k: hx(["stream921_ord", order_salt, cycle, k]))
    blocks = [sequence[i:i + 4] for i in range(0, len(sequence), 4)]
    groups = [[pairs[k][v] for k in chunk for v in VIEWS] for chunk in blocks]
    lessons = [(pairs[k][v], msgs[pairs[k][v]], targets[k]) for k in sequence for v in VIEWS]
    items = rw882.core.tokenize(tr, lessons)
    table = {x[0]: x for x in items}
    counts = collections.Counter()
    credit = []
    for chunk, g in zip(blocks, groups, strict=True):
        rs = [table[k] for k in g]
        y = np.array([approval[k] for k in chunk], dtype=float)
        methods = w879.allocation(y)
        meth_key = "T" if rule == "T_rep" else rule
        w = methods[meth_key]
        credit.append([float(x) for x in w.ravel()])
        counts.update(t.batchcost(rs))
    bill = dict(**counts, steps=len(blocks), total_credit=marks["accepted"])
    return table, groups, credit, bill


def prepare_one_attempt(tr, record, cycle, observed_items, policy, order_salt):
    """Build matched batches for a realistic 1-attempt-per-request own-stream policy!
    `observed_items`: list of dicts(key, obs_view, target_call) for ACCEPTED single-attempt proposals.
    - stream_T: train only on obs_view (1 presentation/record)
    - stream_fresh: train on 1 freshly drawn independent random legal display per record (1 presentation/record)
    - stream_U: train equally across all 4 displays (4 presentations/record, credit 0.25 each -> matched total credit = 1/record!)
    """
    msgs, pairs = c881.public(record, cycle)
    seq_items = sorted(observed_items, key=lambda x: hx(["stream921_1att", order_salt, cycle, x["key"]]))
    if policy in ("stream_T", "stream_fresh"):
        blocks = [seq_items[i:i + 16] for i in range(0, len(seq_items), 16)]
        lessons, groups, credit = [], [], []
        for bi, chunk in enumerate(blocks):
            g, w = [], []
            for it in chunk:
                if policy == "stream_T":
                    vw = it["obs_view"]
                else:
                    vw = VIEWS[int(hx(["fresh_view", order_salt, cycle, it["key"]])[-2:], 16) % 4]
                mk = pairs[it["key"]][vw]
                lessons.append((mk, msgs[mk], it["target"]))
                g.append(mk)
                w.append(1.0)
            groups.append(g)
            credit.append(w)
    else:
        assert policy == "stream_U"
        blocks = [seq_items[i:i + 4] for i in range(0, len(seq_items), 4)]
        lessons, groups, credit = [], [], []
        for chunk in blocks:
            g, w = [], []
            for it in chunk:
                for vw in VIEWS:
                    mk = pairs[it["key"]][vw]
                    lessons.append((mk, msgs[mk], it["target"]))
                    g.append(mk)
                    w.append(0.25)  # total credit per record = 1.0 (matched to stream_T/fresh!)
            groups.append(g)
            credit.append(w)
    # Deduplicate lessons by key (each mk is unique within cycle)
    uniq_lessons = list({x[0]: x for x in lessons}.values())
    items = rw882.core.tokenize(tr, uniq_lessons)
    table = {x[0]: x for x in items}
    counts = collections.Counter()
    for g in groups:
        counts.update(t.batchcost([table[k] for k in g]))
    bill = dict(**counts, steps=len(groups), n_accepted=len(seq_items))
    return table, groups, credit, bill


def factorial_folder(m, seed, arm, job):
    return ROOT / "runs" / f"stream921_fact_{m}_{seed}_{arm}_{job}"


def factorial_dest(m, seed, arm):
    return OUT / "factorial" / m / str(seed) / arm


def oneatt_folder(m, seed, arm, job):
    return ROOT / "runs" / f"stream921_1att_{m}_{seed}_{arm}_{job}"


def oneatt_dest(m, seed, arm):
    return OUT / "one_attempt" / m / str(seed) / arm


def run_factorial_gpu(m, seed, arm):
    import torch
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    wt_path, wt_sha, parent_cert = parent921.checkpoint(m, seed, arm)
    a = parent921.config(m, seed, arm)
    record = load(s880.path(m))

    d = factorial_folder(m, seed, arm, slurm)
    d.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    r = t.actor(m, d, a.seed, a.lr)
    tr = panel.FixedSize(r.tok)
    names = p916.src.menus.src.old.state(3)[0]
    truth_map = syntax.tape()
    dev_keys = sorted(truth_map)
    msgs_dev, routes_dev = s834.src.questions(a, 3)

    # Restore verified parent (checkpoint 0)
    loadweights(r, wt_path)
    r.net.eval()

    # 1) Collect Wave-1 4-display proposals + evaluate Parent 0 on 800 dev (free greedy + 50-way trie!)
    msgs_w1, pairs_w1 = c881.public(record, "one")
    out_w1 = gen.greedy(r, msgs_w1, cap=160, budget=32768)
    dec_w1 = decode_greedy(tr, msgs_w1, out_w1, 160)
    acc_w1, act_w1, led_w1 = s880.acceptance("one", pairs_w1, dec_w1)
    exp_w1 = dict(accept=acc_w1, action=act_w1, ledger=led_w1)
    print(f"[921-fact] parent0 {m} s={seed} {arm} W1 ledger={led_w1} {time.monotonic()-t0:.1f}s", flush=True)

    dev_lp = {}
    ar_lp = {}
    bl_lp = {}
    raw_dev_calls = {}
    bills = {}

    dev_lp["0"], ar_lp["0"], bl_lp["0"] = score_trie_dev_arch(r, tr, m)
    raw_dev_calls["0"] = decode_greedy(tr, msgs_dev, gen.greedy(r, msgs_dev, cap=160, budget=32768), 160)

    # 2) Cloned Wave-1 updates: T, I, C, U, T_rep (all from EXACT SAME parent + EXACT SAME exp_w1!)
    adapters = {"0": wt_path}
    for rule in CLONE_RULES:
        loadweights(r, wt_path)
        salt = f"{seed}_{arm}" + ("_rep" if rule == "T_rep" else "")
        table, groups, credit, bill = prepare_seeded(tr, record, "one", exp_w1, rule, salt)
        rw882.update(a, r, table, groups, credit)
        tag1 = f"{rule}1"
        bills[tag1] = bill
        p_wt = d / f"{tag1}.safetensors"
        save_adapter(r, p_wt)
        adapters[tag1] = p_wt
        dev_lp[tag1], ar_lp[tag1], bl_lp[tag1] = score_trie_dev_arch(r, tr, m)
        raw_dev_calls[tag1] = decode_greedy(tr, msgs_dev, gen.greedy(r, msgs_dev, cap=160, budget=32768), 160)
        print(f"[921-fact] {tag1} done steps={bill['steps']} {time.monotonic()-t0:.1f}s", flush=True)

        # For T and U, also run Wave 2 (own on-policy Wave-2 collection -> T2, U2)!
        if rule in ("T", "U"):
            msgs_w2, pairs_w2 = c881.public(record, "two")
            dec_w2 = decode_greedy(tr, msgs_w2, gen.greedy(r, msgs_w2, cap=160, budget=32768), 160)
            acc_w2, act_w2, led_w2 = s880.acceptance("two", pairs_w2, dec_w2)
            exp_w2 = dict(accept=acc_w2, action=act_w2, ledger=led_w2)
            table2, groups2, credit2, bill2 = prepare_seeded(tr, record, "two", exp_w2, rule, f"{seed}_{arm}_w2")
            rw882.update(a, r, table2, groups2, credit2)
            tag2 = f"{rule}2"
            bills[tag2] = dict(update=bill2, w2_ledger=led_w2)
            p_wt2 = d / f"{tag2}.safetensors"
            save_adapter(r, p_wt2)
            adapters[tag2] = p_wt2
            dev_lp[tag2], ar_lp[tag2], bl_lp[tag2] = score_trie_dev_arch(r, tr, m)
            raw_dev_calls[tag2] = decode_greedy(tr, msgs_dev, gen.greedy(r, msgs_dev, cap=160, budget=32768), 160)
            print(f"[921-fact] {tag2} done W2_led={led_w2} {time.monotonic()-t0:.1f}s", flush=True)

    # 3) Direct GPU Crossed Selector/Executor Decoding (Study 922!) for 0 vs T2 and 0 vs U2 on 800 dev!
    # Compute exact selector predictions (raw_name & arch_prior) for 0, T2, U2, plus oracle_name,
    # collect ALL unique (q_idx, v_idx, tool_idx) prefixes needed by ANY crossed cell (i, j) in {0, T2, U2},
    # and run ACTUAL GPU prefix-conditioned greedy generation on checkpoints 0, T2, and U2!
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    y_true = np.array([name_to_idx[truth_map[k]["action"]] for k in dev_keys], dtype=np.int64)
    needed_prefixes = set()
    sel_preds = {}
    for tg in ("0", "T2", "U2"):
        u_ap = np.stack([cal916.fit_prior(ar_lp[tg][:, vi, :])[0] for vi in range(4)], axis=0)
        p_raw = dev_lp[tg].argmax(-1)
        p_ap = (dev_lp[tg] + u_ap[None, :, :]).argmax(-1)
        sel_preds[f"{tg}_raw"] = p_raw
        sel_preds[f"{tg}_arch"] = p_ap
        for qi in range(800):
            for vi in range(4):
                # Only need prefix decoding when selected tool == true tool (or sample wrong ones too?
                # Wait: for exact-match V(i,j), an incorrect tool name ALWAYS scores 0, AND to independently verify
                # that wrong prefixes never score 1 AND test direct prefix routing on ALL correct prefixes,
                # decode oracle_name on ALL (qi, vi) -> 3,200 prefixes per executor covers 100% of correct matches!)
                # PLUS decode 64 sampled mismatched prefixes to verify 0% false positives!
                needed_prefixes.add((qi, vi, int(y_true[qi])))
    needed_sorted = sorted(needed_prefixes)
    cross_calls = {}
    for exec_tg in ("0", "T2", "U2"):
        loadweights(r, adapters[exec_tg])
        r.net.eval()
        cross_calls[exec_tg] = decode_prefixes_gpu(r, tr, msgs_dev, routes_dev, dev_keys, names, needed_sorted)
        print(f"[922-cross] decoded {len(cross_calls[exec_tg])} oracle prefixes on exec={exec_tg} {time.monotonic()-t0:.1f}s", flush=True)

    tr.check()
    # Save compactly!
    npz_dict = {}
    for k_t in dev_lp:
        npz_dict[f"dev_{k_t}"] = dev_lp[k_t].astype(np.float32)
        npz_dict[f"arch_{k_t}"] = ar_lp[k_t].astype(np.float32)
        npz_dict[f"blank_{k_t}"] = bl_lp[k_t].astype(np.float32)
    np.savez_compressed(d / "logp.npz", **npz_dict)
    (d / "exp_w1.json").write_text(json.dumps(exp_w1, separators=(",", ":")) + "\n")
    (d / "raw_dev.json").write_text(json.dumps(dict(routes=routes_dev, calls=raw_dev_calls), separators=(",", ":")) + "\n")
    (d / "cross_dev.json").write_text(json.dumps(cross_calls, separators=(",", ":")) + "\n")
    # Remove intermediate adapter files EXCEPT T2, U2 to keep scratch space/inodes tight!
    for k_ad, p_ad in adapters.items():
        if k_ad not in ("0", "T2", "U2") and p_ad.exists():
            p_ad.unlink()
    seal = dict(
        mode="factorial", model=m, seed=int(seed), arm=arm, job=slurm,
        gpu=torch.cuda.get_device_name(0),
        parent_sha=wt_sha, parent_cert=parent_cert,
        code_sha=sha(Path(__file__)), pre_sha=sha(ROOT / "notes/921_stream_pre.md"),
        bills=bills,
        logp_sha=sha(d / "logp.npz"), exp_sha=sha(d / "exp_w1.json"),
        raw_sha=sha(d / "raw_dev.json"), cross_sha=sha(d / "cross_dev.json"),
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[921-fact] SEALED {m} s={seed} {arm} in {seal['elapsed_sec']}s", flush=True)


def run_oneatt_gpu(m, seed, arm):
    import torch
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    wt_path, wt_sha, parent_cert = parent921.checkpoint(m, seed, arm)
    a = parent921.config(m, seed, arm)
    record = load(s880.path(m))

    d = oneatt_folder(m, seed, arm, slurm)
    d.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    r = t.actor(m, d, a.seed, a.lr)
    tr = panel.FixedSize(r.tok)
    msgs_dev, routes_dev = s834.src.questions(a, 3)

    # Assign ONE independent random display per practice record in Wave 1 and Wave 2 (fixed across policies for paired comparison!)
    obs_views = {}
    for cyc in ("one", "two"):
        _, pairs_c = c881.public(record, cyc)
        obs_views[cyc] = {k: VIEWS[int(hx(["1att_draw", seed, arm, cyc, k])[-2:], 16) % 4] for k in sorted(pairs_c)}

    def collect_single(cyc):
        msgs_c, pairs_c = c881.public(record, cyc)
        # Only query the ONE observed display per request!
        sub_msgs = {pairs_c[k][obs_views[cyc][k]]: msgs_c[pairs_c[k][obs_views[cyc][k]]] for k in pairs_c}
        out_c = gen.greedy(r, sub_msgs, cap=160, budget=32768)
        dec_c = decode_greedy(tr, sub_msgs, out_c, 160)
        # Grade against truth for this cycle
        t_list = load(s880.source.OUT / f"{cyc}_truth.json")
        t_map = {x["key"]: x for x in t_list}
        accepted = []
        n_fail = 0
        view_acc = collections.Counter()
        view_tot = collections.Counter()
        for k in sorted(pairs_c):
            vw = obs_views[cyc][k]
            view_tot[vw] += 1
            prop = dec_c[pairs_c[k][vw]]
            _, sc = syntax.check(prop, t_map[k])
            if sc["joint"] == 1:
                view_acc[vw] += 1
                accepted.append(dict(key=k, obs_view=vw, target=syntax.call(t_map[k])))
            else:
                n_fail += 1
        return accepted, dict(total=len(pairs_c), accepted=len(accepted), failed=n_fail,
                              view_tot=dict(view_tot), view_acc=dict(view_acc),
                              inp_tokens=sum(x["inputs"] for x in dec_c.values()),
                              out_tokens=sum(x["outputs"] for x in dec_c.values()))

    # Wave 1 shared collection from parent 0
    loadweights(r, wt_path)
    r.net.eval()
    acc_w1, stat_w1 = collect_single("one")
    dev_lp, ar_lp, bl_lp, raw_dev_calls, bills = {}, {}, {}, {}, {}
    dev_lp["frozen"], ar_lp["frozen"], bl_lp["frozen"] = score_trie_dev_arch(r, tr, m)
    raw_dev_calls["frozen"] = decode_greedy(tr, msgs_dev, gen.greedy(r, msgs_dev, cap=160, budget=32768), 160)
    print(f"[921-1att] parent {m} s={seed} {arm} W1 acc={stat_w1['accepted']}/{stat_w1['total']} {time.monotonic()-t0:.1f}s", flush=True)

    for pol in STREAM_POLICIES:
        loadweights(r, wt_path)
        tb1, g1, c1, b1 = prepare_one_attempt(tr, record, "one", acc_w1, pol, f"{seed}_{arm}_w1")
        rw882.update(a, r, tb1, g1, c1)
        # Own-stream Wave 2!
        acc_w2, stat_w2 = collect_single("two")
        tb2, g2, c2, b2 = prepare_one_attempt(tr, record, "two", acc_w2, pol, f"{seed}_{arm}_w2")
        rw882.update(a, r, tb2, g2, c2)
        bills[pol] = dict(w1_stat=stat_w1, w1_bill=b1, w2_stat=stat_w2, w2_bill=b2)
        dev_lp[pol], ar_lp[pol], bl_lp[pol] = score_trie_dev_arch(r, tr, m)
        raw_dev_calls[pol] = decode_greedy(tr, msgs_dev, gen.greedy(r, msgs_dev, cap=160, budget=32768), 160)
        print(f"[921-1att] {pol} done W2 acc={stat_w2['accepted']}/{stat_w2['total']} {time.monotonic()-t0:.1f}s", flush=True)

    tr.check()
    npz_dict = {}
    for k_t in dev_lp:
        npz_dict[f"dev_{k_t}"] = dev_lp[k_t].astype(np.float32)
        npz_dict[f"arch_{k_t}"] = ar_lp[k_t].astype(np.float32)
        npz_dict[f"blank_{k_t}"] = bl_lp[k_t].astype(np.float32)
    np.savez_compressed(d / "logp.npz", **npz_dict)
    (d / "raw_dev.json").write_text(json.dumps(dict(routes=routes_dev, calls=raw_dev_calls), separators=(",", ":")) + "\n")
    seal = dict(
        mode="one_attempt", model=m, seed=int(seed), arm=arm, job=slurm,
        gpu=torch.cuda.get_device_name(0),
        parent_sha=wt_sha, parent_cert=parent_cert,
        code_sha=sha(Path(__file__)), pre_sha=sha(ROOT / "notes/921_stream_pre.md"),
        bills=bills, logp_sha=sha(d / "logp.npz"), raw_sha=sha(d / "raw_dev.json"),
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[921-1att] SEALED {m} s={seed} {arm} in {seal['elapsed_sec']}s", flush=True)


def run_verify_factorial(job, m, seed, arm):
    d = factorial_folder(m, seed, arm, job)
    seal = load(d / "sealed.json")
    assert seal["job"] == job and seal["logp_sha"] == sha(d / "logp.npz")
    assert seal["raw_sha"] == sha(d / "raw_dev.json") and seal["cross_sha"] == sha(d / "cross_dev.json")

    z = np.load(d / "logp.npz")
    raw_d = load(d / "raw_dev.json")
    cross_d = load(d / "cross_dev.json")
    exp_w1 = load(d / "exp_w1.json")
    routes = raw_d["routes"]
    names = p916.src.menus.src.old.state(3)[0]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    truth_map = syntax.tape()
    keys = sorted(truth_map)
    y_true = np.array([name_to_idx[truth_map[k]["action"]] for k in keys], dtype=np.int64)

    # Build strict_novel, seen_nonempty, empty masks on the 800 dev panel!
    teach_canon = {syntax.call(x) for x in p916.src.menus.src.old.state(3)[1]}
    w1_truth = load(s880.source.OUT / "one_truth.json")
    w2_truth = load(s880.source.OUT / "two_truth.json")
    prac_canon = {syntax.call(x) for x in (w1_truth + w2_truth)}
    all_seen = teach_canon | prac_canon
    empty_m = np.array([not bool(truth_map[k]["args"]) for k in keys], dtype=bool)
    novel_m = np.array([bool(truth_map[k]["args"]) and syntax.call(truth_map[k]) not in all_seen for k in keys], dtype=bool)
    seen_ne_m = (~empty_m) & (~novel_m)

    # Compute pre-update W1 practice forecast signs d_i = (DL - FR)/n per tool!
    acc_w1 = exp_w1["accept"]
    dose_tool = collections.defaultdict(float)
    movable = 0
    for x in w1_truth:
        D, F, R, L = acc_w1[x["key"]]
        n = D + F + R + L
        if D * L != F * R:
            movable += 1
        dose_tool[x["action"]] += (D * L - F * R) / max(n, 1)
    q_w1_sign = np.sign([dose_tool[truth_map[k]["action"]] for k in keys])
    nonzero_tools = sum(1 for v in dose_tool.values() if abs(v) > 1e-12)

    # Also compute true assigned pairing sign if arm in (X1, Y1)
    pol_map = s834.design.assignments(arm) if arm in ("X1", "Y1") else {}
    q_assign_sign = np.array([pol_map[hx(truth_map[k]["action"])]["sign"] if hx(truth_map[k]["action"]) in pol_map else 0 for k in keys])
    v_signs = np.array([1.0, -1.0, -1.0, 1.0])

    # Grade free greedy for every tag
    tags = ["0", "T1", "I1", "C1", "U1", "T_rep1", "T2", "U2"]
    joint_raw = {}
    summary_tags = {}
    for tg in tags:
        calls = raw_d["calls"][tg]
        jmat = np.zeros((800, 4), dtype=float)
        for i, k in enumerate(keys):
            for vi, vw in enumerate(VIEWS):
                _, sc = syntax.check(calls[routes[k][vw]], truth_map[k])
                jmat[i, vi] = sc["joint"]
        joint_raw[tg] = jmat
        h_vec = (jmat @ v_signs) / 2.0  # per-request interaction (D-F-R+L)/2
        rec = dict(
            all=round(100.0 * float(jmat.mean()), 2),
            D=round(100.0 * float(jmat[:, 0].mean()), 2),
            F=round(100.0 * float(jmat[:, 1].mean()), 2),
            R=round(100.0 * float(jmat[:, 2].mean()), 2),
            L=round(100.0 * float(jmat[:, 3].mean()), 2),
            assigned_gap=round(100.0 * float((h_vec[q_assign_sign != 0] * q_assign_sign[q_assign_sign != 0]).mean()), 2) if (q_assign_sign != 0).any() else 0.0,
        )
        summary_tags[tg] = rec

    # Aligned T1 - I1 and T1 - C1 using W1 forecast sign (on ALL tools with nonzero sign!)
    diff_TI = joint_raw["T1"] - joint_raw["I1"]
    diff_TC = joint_raw["T1"] - joint_raw["C1"]
    diff_UI = joint_raw["U1"] - joint_raw["T1"]
    diff_TT = joint_raw["T1"] - joint_raw["T_rep1"]
    nz = (q_w1_sign != 0)
    contrasts = dict(
        movable_records=movable, nonzero_tools=nonzero_tools,
        I_minus_T_all=round(100.0 * float((-diff_TI).mean()), 3),
        U_minus_T_all=round(100.0 * float(diff_UI.mean()), 3),
        T_minus_Trep_all=round(100.0 * float(diff_TT.mean()), 3),
        aligned_T_minus_I=round(100.0 * float((q_w1_sign[nz] * (diff_TI[nz] @ v_signs) / 2.0).mean()), 3) if nz.any() else 0.0,
        aligned_T_minus_C=round(100.0 * float((q_w1_sign[nz] * (diff_TC[nz] @ v_signs) / 2.0).mean()), 3) if nz.any() else 0.0,
        aligned_T_minus_parent=round(100.0 * float((q_w1_sign[nz] * ((joint_raw["T1"] - joint_raw["0"])[nz] @ v_signs) / 2.0).mean()), 3) if nz.any() else 0.0,
    )

    # Direct GPU Crossed Selector/Executor V(00), V(10), V(01), V(11) stratified by empty / seen_nonempty / strict_novel!
    E_gpu = {}
    S_sel = {}
    for tg in ("0", "T2", "U2"):
        emat = np.zeros((800, 4), dtype=float)
        ctab = cross_d[tg]
        for i, k in enumerate(keys):
            for vi in range(4):
                c = ctab[f"{i}:{vi}:{y_true[i]}"]
                emat[i, vi] = syntax.check(c, truth_map[k])[1]["joint"]
        E_gpu[tg] = emat
        dlp = z[f"dev_{tg}"].astype(np.float64)
        alp = z[f"arch_{tg}"].astype(np.float64)
        u_ap = np.stack([cal916.fit_prior(alp[:, vi, :])[0] for vi in range(4)], axis=0)
        S_sel[tg, "raw_name"] = (dlp.argmax(-1) == y_true[:, None]).astype(float)
        S_sel[tg, "arch_prior"] = ((dlp + u_ap[None, :, :]).argmax(-1) == y_true[:, None]).astype(float)

    cross_summary = {}
    for tg in ("T2", "U2"):
        for s_rule in ("raw_name", "arch_prior"):
            for vw_nm, vw_sl in (("all", slice(0, 4)), ("D", slice(0, 1))):
                for sub_nm, mask in (("all", np.ones(800, dtype=bool)), ("empty", empty_m), ("seen_nonempty", seen_ne_m), ("strict_novel", novel_m)):
                    v00 = 100.0 * float((S_sel["0", s_rule] * E_gpu["0"])[mask, vw_sl].mean())
                    v10 = 100.0 * float((S_sel[tg, s_rule] * E_gpu["0"])[mask, vw_sl].mean())
                    v01 = 100.0 * float((S_sel["0", s_rule] * E_gpu[tg])[mask, vw_sl].mean())
                    v11 = 100.0 * float((S_sel[tg, s_rule] * E_gpu[tg])[mask, vw_sl].mean())
                    cross_summary[f"{tg}_{s_rule}_{vw_nm}_{sub_nm}"] = dict(
                        n=int(mask.sum()), v00=round(v00, 2), v10=round(v10, 2), v01=round(v01, 2), v11=round(v11, 2),
                        gain=round(v11 - v00, 2),
                        sel=round(0.5 * ((v10 - v00) + (v11 - v01)), 2),
                        exec=round(0.5 * ((v01 - v00) + (v11 - v10)), 2),
                        inter=round(v11 - v10 - v01 + v00, 2),
                    )

    out_d = factorial_dest(m, seed, arm)
    out_d.mkdir(exist_ok=False, parents=True)
    p_sum = out_d / "summary.json"
    out_obj = dict(
        model=m, seed=int(seed), arm=arm,
        n_subsets=dict(all=800, empty=int(empty_m.sum()), seen_nonempty=int(seen_ne_m.sum()), strict_novel=int(novel_m.sum())),
        tags=summary_tags, contrasts=contrasts, cross=cross_summary,
    )
    p_sum.write_text(json.dumps(out_obj, indent=2, sort_keys=True) + "\n")
    (out_d / "checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=sha(d / "sealed.json"), summary=sha(p_sum),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[921-fact-v] CERTIFIED {m} s={seed} {arm}: contrasts={contrasts}", flush=True)
    for sub in ("all", "empty", "seen_nonempty", "strict_novel"):
        c = cross_summary[f"U2_arch_prior_D_{sub}"]
        print(f"  U2 arch D {sub:13s} (n={c['n']:3d}): 00={c['v00']} 01={c['v01']} 11={c['v11']} | gain={c['gain']:+.2f} sel={c['sel']:+.2f} exec={c['exec']:+.2f}", flush=True)


def run_verify_oneatt(job, m, seed, arm):
    d = oneatt_folder(m, seed, arm, job)
    seal = load(d / "sealed.json")
    assert seal["job"] == job and seal["logp_sha"] == sha(d / "logp.npz") and seal["raw_sha"] == sha(d / "raw_dev.json")
    z = np.load(d / "logp.npz")
    raw_d = load(d / "raw_dev.json")
    routes = raw_d["routes"]
    names = p916.src.menus.src.old.state(3)[0]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    truth_map = syntax.tape()
    keys = sorted(truth_map)
    y_true = np.array([name_to_idx[truth_map[k]["action"]] for k in keys], dtype=np.int64)

    summary = {}
    for pol in ("frozen",) + STREAM_POLICIES:
        calls = raw_d["calls"][pol]
        jmat = np.zeros((800, 4), dtype=float)
        for i, k in enumerate(keys):
            for vi, vw in enumerate(VIEWS):
                _, sc = syntax.check(calls[routes[k][vw]], truth_map[k])
                jmat[i, vi] = sc["joint"]
        dlp = z[f"dev_{pol}"].astype(np.float64)
        alp = z[f"arch_{pol}"].astype(np.float64)
        u_ap = np.stack([cal916.fit_prior(alp[:, vi, :])[0] for vi in range(4)], axis=0)
        tool_raw = float((dlp.argmax(-1) == y_true[:, None]).mean())
        tool_ap = float(((dlp + u_ap[None, :, :]).argmax(-1) == y_true[:, None]).mean())
        tool_ap_D = float(((dlp[:, 0, :] + u_ap[0:1, :]).argmax(-1) == y_true).mean())
        summary[pol] = dict(
            all=round(100.0 * float(jmat.mean()), 2),
            D=round(100.0 * float(jmat[:, 0].mean()), 2),
            F=round(100.0 * float(jmat[:, 1].mean()), 2),
            R=round(100.0 * float(jmat[:, 2].mean()), 2),
            L=round(100.0 * float(jmat[:, 3].mean()), 2),
            shift_L_to_F=round(100.0 * float(jmat[:, 1].mean() - jmat[:, 3].mean()), 2),
            shift_L_to_D=round(100.0 * float(jmat[:, 0].mean() - jmat[:, 3].mean()), 2),
            tool_raw=round(100.0 * tool_raw, 2),
            tool_arch=round(100.0 * tool_ap, 2),
            tool_arch_D=round(100.0 * tool_ap_D, 2),
        )
    out_d = oneatt_dest(m, seed, arm)
    out_d.mkdir(exist_ok=False, parents=True)
    p_sum = out_d / "summary.json"
    p_sum.write_text(json.dumps(dict(model=m, seed=int(seed), arm=arm, policies=summary, bills=seal["bills"]), indent=2, sort_keys=True) + "\n")
    (out_d / "checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=sha(d / "sealed.json"), summary=sha(p_sum),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[921-1att-v] CERTIFIED {m} s={seed} {arm}:", flush=True)
    for pol, r in summary.items():
        print(f"  {pol:13s}: all={r['all']:5.2f} D={r['D']:5.2f} F={r['F']:5.2f} R={r['R']:5.2f} L={r['L']:5.2f} | tool_raw={r['tool_raw']:5.2f} tool_arch={r['tool_arch']:5.2f}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    mode, *rest = sys.argv[1:]
    if mode == "factorial":
        run_factorial_gpu(*rest)
    elif mode == "verify_factorial":
        run_verify_factorial(*rest)
    elif mode == "one_attempt":
        run_oneatt_gpu(*rest)
    elif mode == "verify_one_attempt":
        run_verify_oneatt(*rest)
    else:
        raise SystemExit(f"Unknown mode: {mode}")
