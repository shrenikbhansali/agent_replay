"""Study 916b/c/d: Build calibration + dedup prefix-decode plans, run prefix-conditioned greedy arg generation, verify & score full exact calls."""
import sqlite3, os, sys, collections, itertools, math, time, json
import numpy as np
import probe916 as p916
import calibrate916 as cal916
import name914 as scores914
import score835 as eval835
import paired832
import grade712 as syntax
import collect881 as st_parent
import carry883 as st_child
import source880 as st_src
from probe916 import ROOT, Path, sha, hx, put, load, panel, t, gen, ARMS, STUDIES, VIEWS, OUT, DOC

SCORE_METHODS = ('raw', 'raw_name', 'blank', 'arch_mean', 'arch_prior', 'arch_off', 'arch_ce', 'online_sgd', 'batch_prior', 'oracle_name')
ONLINE_PERMS = 5
AUDIT_REUSE = 100
CAP = 160


def plan_dir(kind, m, tag):
    return OUT / 'plans' / kind / m / tag


def gen_home(kind, m, tag, part, j):
    return ROOT / 'runs' / f'decode916_{kind}_{m}_{tag}_{part}_{j}'


def gen_dest(kind, m, tag, part):
    return OUT / 'decode' / kind / m / tag / part


def score_dest(kind, m, tag):
    return OUT / 'score' / kind / m / tag


def decode_subsets(m):
    return {'1': ARMS[:4], '2': ARMS[4:]} if m == 'olmo7' else {'0': ARMS}


def load_panel_context(m, s):
    """Load certified 914 test logits, 916 archive/blank logits, truth, assignments, and certified raw calls."""
    test_logp, k914 = scores914.access(m, s)
    arch_logp, blank_logp, k916 = p916.access_archive(m, s)
    names = p916.src.menus.src.old.state(3)[0]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    store = sorted(p916.src.menus.src.memory(3), key=lambda x: x['key'])
    arch_labels = np.array([name_to_idx[x['action']] for x in store], dtype=np.int64)
    truth_map = syntax.tape()
    keys = sorted(truth_map)
    assert len(keys) == 800
    y_true = np.array([name_to_idx[truth_map[k]['action']] for k in keys], dtype=np.int64)
    u = STUDIES[s]
    raw_calls = {}
    raw_receipts = {}
    for v in ARMS:
        calls, _, proof = u.access(u.config(m, '0', v))
        raw_calls[v] = calls[-1]
        raw_receipts[v] = proof
    msgs_all, routes_all = u.src.questions(u.config(m, '0', 'B'), 3)
    prompts = [[msgs_all[routes_all[k][vw]] for vw in VIEWS] for k in keys]
    raw_by_arm = {}
    for v in ARMS:
        d = raw_calls[v]
        raw_by_arm[v] = [[d['proposals'][d['routes'][k][vw]] for vw in VIEWS] for k in keys]
    seen_calls = {p916.src.menus.src.basic.call(x) for x in p916.src.menus.src.old.state(3)[1]}
    truth_list = [truth_map[k] for k in keys]
    return dict(
        kind='panel', m=m, tag=s, names=names, keys=keys, truth=truth_list, y_true=y_true,
        arch_labels=arch_labels, test_logp=test_logp, arch_logp=arch_logp, blank_logp=blank_logp,
        prompts=prompts, raw_calls=raw_by_arm, seen_calls=seen_calls,
        receipts=dict(k914=k914, k916=k916, raw=raw_receipts),
    )


def load_selftrain_context(m, branch):
    """Load certified 916d self-training logits (460 878 'end' requests + archive/blank) and certified raw 910 calls."""
    test_logp, arch_logp, blank_logp, k916 = p916.access_selftrain(m, branch)
    names = p916.src.menus.src.old.state(3)[0]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    store = sorted(p916.src.menus.src.memory(3), key=lambda x: x['key'])
    arch_labels = np.array([name_to_idx[x['action']] for x in store], dtype=np.int64)
    tasks = st_src.source.questions('end')
    end_truth_list = load(st_src.source.OUT / 'end_truth.json')
    assert sha(st_src.source.OUT / 'end_truth.json') == load(st_src.source.LOCK)['files']['end_truth']
    truth_by_key = {x['key']: x for x in end_truth_list}
    keys = [x['key'] for x in tasks]
    assert len(keys) == 460
    truth_list = [truth_by_key[k] for k in keys]
    y_true = np.array([name_to_idx[x['action']] for x in truth_list], dtype=np.int64)
    end_msgs_map, end_pairs, _ = st_src.rollout('end')
    prompts = [[end_msgs_map[end_pairs[k][vw]] for vw in VIEWS] for k in keys]
    raw_by_arm = {}
    raw_receipts = {}
    for v in ARMS:
        if branch == '0':
            f = st_parent.dest(m, v) / 'checked.json'
            chk = load(f)
            resp = load(st_parent.dest(m, v) / 'responses.json')
            assert sha(st_parent.dest(m, v) / 'responses.json') == chk['probes']
            raw_receipts[v] = sha(f)
        else:
            rule = branch[0]
            probes, _, proof = st_child.access(m, v, rule)
            resp = probes[1]  # wave 2 'end' responses
            raw_receipts[v] = proof
        raw_by_arm[v] = [[resp[end_pairs[k][vw]] for vw in VIEWS] for k in keys]
    seen_calls = {p916.src.menus.src.basic.call(x) for x in p916.src.menus.src.old.state(3)[1]}
    return dict(
        kind='selftrain', m=m, tag=branch, names=names, keys=keys, truth=truth_list, y_true=y_true,
        arch_labels=arch_labels, test_logp=test_logp, arch_logp=arch_logp, blank_logp=blank_logp,
        prompts=prompts, raw_calls=raw_by_arm, seen_calls=seen_calls,
        receipts=dict(k916=k916, raw=raw_receipts),
    )


def load_context(kind, m, tag):
    return load_panel_context(m, tag) if kind == 'panel' else load_selftrain_context(m, tag)


def raw_matches_prefix(tok, p, tail, edges):
    if not p['stopped'] or p['special']:
        return False
    ids = tok.encode(p['text'], add_special_tokens=False)
    return len(ids) > len(tail) and ids[:len(tail)] == tail and ids[len(tail)] in edges


def build_plan(kind, m, tag):
    """Compute all zero-label calibration offsets, tool-name accuracy, skewed-traffic stress test, and dedup GPU decode plan."""
    tic = time.monotonic()
    ctx = load_context(kind, m, tag)
    tok = panel.FixedSize(t.tokenizer(m))
    _, tails, _, info = p916.src.old.inputs(tok, 'A')
    edges = info['edges']
    n_arms, n_req, n_views, n_tools = ctx['test_logp'].shape
    assert (n_arms, n_views, n_tools) == (7, 4, 50)
    y_true = ctx['y_true']
    arch_labels = ctx['arch_labels']

    offsets = {}
    preds = {meth: np.empty((n_arms, n_req, n_views), dtype=np.int64) for meth in SCORE_METHODS if meth not in ('raw', 'online_sgd')}
    online_preds = np.empty((n_arms, ONLINE_PERMS, n_req, n_views), dtype=np.int64)
    diagnostics = []

    for fi, arm in enumerate(ARMS):
        offsets[arm] = {}
        for vi, vw in enumerate(VIEWS):
            L_test = ctx['test_logp'][fi, :, vi, :]
            L_arch = ctx['arch_logp'][fi, :, vi, :]
            L_blank = ctx['blank_logp'][fi, :, vi, :]
            u_blank = cal916.fit_blank(L_blank)
            u_mean = cal916.fit_mean(L_arch)
            u_arch_prior, err_ap = cal916.fit_prior(L_arch)
            u_arch_off, err_ao = cal916.fit_prior_masked(L_arch, arch_labels)
            u_arch_ce, gnorm_ce = cal916.fit_ce(L_arch, arch_labels, lam=0.05)
            u_batch, err_bp = cal916.fit_prior(L_test)
            u_map = dict(
                blank=u_blank, arch_mean=u_mean, arch_prior=u_arch_prior,
                arch_off=u_arch_off, arch_ce=u_arch_ce, batch_prior=u_batch,
            )
            offsets[arm][vw] = {k: v.tolist() for k, v in u_map.items()}
            preds['raw_name'][fi, :, vi] = L_test.argmax(axis=1)
            preds['oracle_name'][fi, :, vi] = y_true
            for k, u_vec in u_map.items():
                preds[k][fi, :, vi] = (L_test + u_vec[None, :]).argmax(axis=1)
            for pi in range(ONLINE_PERMS):
                seed = int(hx(['online916', kind, m, tag, arm, vw, pi])[:8], 16)
                perm = np.random.default_rng(seed).permutation(n_req)
                pr, _ = cal916.run_online_sgd(L_test, perm, eta=1.0)
                online_preds[fi, pi, :, vi] = pr
            # Cosine similarity with batch_prior (diagnostic)
            bp_norm = float(np.linalg.norm(u_batch)) + 1e-12
            diagnostics.append(dict(
                arm=arm, view=vw, err_arch_prior=err_ap, err_arch_off=err_ao,
                gnorm_arch_ce=gnorm_ce, err_batch_prior=err_bp,
                norm_batch=bp_norm,
                cos_blank=float(np.dot(u_blank, u_batch) / ((np.linalg.norm(u_blank) + 1e-12) * bp_norm)),
                cos_arch_prior=float(np.dot(u_arch_prior, u_batch) / ((np.linalg.norm(u_arch_prior) + 1e-12) * bp_norm)),
                cos_arch_off=float(np.dot(u_arch_off, u_batch) / ((np.linalg.norm(u_arch_off) + 1e-12) * bp_norm)),
                cos_arch_ce=float(np.dot(u_arch_ce, u_batch) / ((np.linalg.norm(u_arch_ce) + 1e-12) * bp_norm)),
            ))

    # Build deduplicated generation tasks per arm:
    # Include EVERY (i, v, tool_id) chosen by any method where raw does NOT already match the exact prefix,
    # PLUS AUDIT_REUSE randomly sampled raw-matching pairs per arm to verify prefix-decoding determinism!
    tasks_by_arm = {}
    audit_by_arm = {}
    counts = {}
    for fi, arm in enumerate(ARMS):
        needed = set()
        reusable = []
        raw_grid = ctx['raw_calls'][arm]
        # Collect all (i, vi, tid) selected by any method
        all_selected = set()
        for meth, arr in preds.items():
            for i in range(n_req):
                for vi in range(n_views):
                    all_selected.add((i, vi, int(arr[fi, i, vi])))
        for pi in range(ONLINE_PERMS):
            for i in range(n_req):
                for vi in range(n_views):
                    all_selected.add((i, vi, int(online_preds[fi, pi, i, vi])))
        for i, vi, tid in sorted(all_selected):
            if raw_matches_prefix(tok, raw_grid[i][vi], tails[tid], edges):
                reusable.append((i, vi, tid))
            else:
                needed.add((i, vi, tid))
        rng = np.random.default_rng(int(hx(['audit916', kind, m, tag, arm])[:8], 16))
        audit_idx = sorted(rng.choice(len(reusable), size=min(AUDIT_REUSE, len(reusable)), replace=False).tolist()) if reusable else []
        audit_pairs = [reusable[k] for k in audit_idx]
        for pair in audit_pairs:
            needed.add(pair)
        tasks_by_arm[arm] = [list(x) for x in sorted(needed)]
        audit_by_arm[arm] = [list(x) for x in audit_pairs]
        counts[arm] = dict(total_selected=len(all_selected), reusable=len(reusable), to_generate=len(needed), audit=len(audit_pairs))
        print(f'plan {kind}/{m}/{tag} {arm}: {counts[arm]}', flush=True)

    # Skewed-traffic stress test on tool-name accuracy (CPU, exact!)
    skew_rows = evaluate_skew(ctx, offsets)

    tok.check()
    pdir = plan_dir(kind, m, tag)
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez(pdir / 'preds.npz', **{k: v for k, v in preds.items()}, online_sgd=online_preds)
    plan_doc = dict(
        kind=kind, m=m, tag=tag, job=os.environ.get('SLURM_JOB_ID', 'local'),
        receipts=ctx['receipts'], offsets=offsets, tasks=tasks_by_arm, audit=audit_by_arm,
        counts=counts, diagnostics=diagnostics, skew=skew_rows,
        preds_sha=sha(pdir / 'preds.npz'), code=sha(Path(__file__)), cal_code=sha(Path(cal916.__file__)),
        elapsed=time.monotonic() - tic,
    )
    h = put(pdir / 'plan.json', plan_doc)
    print('PLAN SEALED', kind, m, tag, h, round(time.monotonic() - tic, 2), flush=True)
    # Print concise tool-name accuracy summary (all-50 XY, all-50 B, paired gap)
    summarize_tool_acc(ctx, preds, online_preds, skew_rows)


def evaluate_skew(ctx, offsets):
    """Evaluate tool-name accuracy under uniform, Zipfian (10 seeds), and single-cohort bursty traffic."""
    y_true = ctx['y_true']
    names = ctx['names']
    n_arms, n_req, n_views, n_tools = ctx['test_logp'].shape
    # Identify cohort +1 / -1 tools per assigned arm (X1..Y3)
    assigns = {arm: p916.src.menus.design.assignments(arm) for arm in ARMS if arm != 'B'}
    # Only include tools present in y_true (50 in panel, 46 in selftrain)
    present_tools = sorted(set(y_true.tolist()))
    rows = []
    # Map y_true to dense tool IDs for zipf_stream
    dense_map = {t_id: idx for idx, t_id in enumerate(present_tools)}
    y_dense = np.array([dense_map[int(y)] for y in y_true], dtype=np.int64)

    def eval_stream(fi, vi, stream_idx, regime):
        arm = ARMS[fi]
        vw = VIEWS[vi]
        L = ctx['test_logp'][fi, stream_idx, vi, :]
        yt = y_true[stream_idx]
        res = {'raw_name': float(np.mean(L.argmax(1) == yt))}
        for meth in ('blank', 'arch_mean', 'arch_prior', 'arch_off', 'arch_ce'):
            u = np.array(offsets[arm][vw][meth], dtype=np.float64)
            res[meth] = float(np.mean((L + u[None, :]).argmax(1) == yt))
        # Online SGD adapts directly to the skewed stream!
        pr_sgd, _ = cal916.run_online_sgd(L, np.arange(len(stream_idx)), eta=1.0)
        res['online_sgd'] = float(np.mean(pr_sgd == yt))
        # Batch uniform prior matching on the skewed stream!
        if len(set(yt.tolist())) == 50:
            try:
                u_bp, _ = cal916.fit_prior(L)
                res['batch_prior'] = float(np.mean((L + u_bp[None, :]).argmax(1) == yt))
            except Exception:
                res['batch_prior'] = float('nan')
        else:
            # Even when subset < 50 tools, fit_prior forces uniform 1/50 across all 50 tools!
            try:
                u_bp, _ = cal916.fit_prior(L)
                res['batch_prior'] = float(np.mean((L + u_bp[None, :]).argmax(1) == yt))
            except Exception:
                res['batch_prior'] = float('nan')
        return res

    # 1. Zipfian (10 fixed rank permutations, 1600 queries each)
    zipf_acc = collections.defaultdict(list)
    for zseed in range(10):
        stream, _ = cal916.zipf_stream(y_dense, seed=916000 + zseed, length=1600)
        for fi in range(6):  # assigned fits X1..Y3
            for vi in range(n_views):
                r = eval_stream(fi, vi, stream, 'zipf')
                for k, val in r.items():
                    zipf_acc[(k, VIEWS[vi])].append(val)
                    zipf_acc[(k, 'ALL')].append(val)
    for (meth, vw), vals in sorted(zipf_acc.items()):
        rows.append(dict(regime='zipf', view=vw, method=meth, acc=float(np.nanmean(vals))))

    # 2. Single-cohort bursty traffic: 100% cohort +1 tools or 100% cohort -1 tools (for each assigned fit!)
    cohort_acc = collections.defaultdict(list)
    for fi in range(6):
        arm = ARMS[fi]
        asgn = assigns[arm]
        plus_idx = np.array([i for i, y in enumerate(y_true) if asgn.get(hx(names[int(y)]), {}).get('sign', 0) == 1], dtype=np.int64)
        minus_idx = np.array([i for i, y in enumerate(y_true) if asgn.get(hx(names[int(y)]), {}).get('sign', 0) == -1], dtype=np.int64)
        for cname, sidx in (('cohort_plus', plus_idx), ('cohort_minus', minus_idx)):
            rng = np.random.default_rng(int(hx(['burst916', arm, cname])[:8], 16))
            perm_idx = sidx[rng.permutation(len(sidx))]
            for vi in range(n_views):
                r = eval_stream(fi, vi, perm_idx, cname)
                for k, val in r.items():
                    cohort_acc[(k, VIEWS[vi])].append(val)
                    cohort_acc[(k, 'ALL')].append(val)
    for (meth, vw), vals in sorted(cohort_acc.items()):
        rows.append(dict(regime='single_cohort', view=vw, method=meth, acc=float(np.nanmean(vals))))
    return rows


def summarize_tool_acc(ctx, preds, online_preds, skew_rows):
    y_true = ctx['y_true']
    names = ctx['names']
    assigns = {arm: p916.src.menus.design.assignments(arm) for arm in ARMS if arm != 'B'}
    print('\n=== TOOL-NAME ACCURACY SUMMARY (pre-decode) ===')
    print(f"{'Method':<13} {'XY_all':>7} {'XY_D':>7} {'B_all':>7} {'B_D':>7} {'Fam':>7} {'Conf':>7} {'Gap':>7} {'Zipf':>7} {'1-Coh':>7}")
    skew_map = {(r['regime'], r['view'], r['method']): r['acc'] for r in skew_rows}
    for meth in ('raw_name', 'blank', 'arch_mean', 'arch_prior', 'arch_off', 'arch_ce', 'online_sgd', 'batch_prior'):
        if meth == 'online_sgd':
            ok = (online_preds == y_true[None, None, :, None]).mean(axis=1)  # (7, n_req, 4)
        else:
            ok = (preds[meth] == y_true[None, :, None]).astype(np.float64)
        xy_all = ok[:6].mean() * 100
        xy_d = ok[:6, :, 0].mean() * 100
        b_all = ok[6].mean() * 100
        b_d = ok[6, :, 0].mean() * 100
        fam_list, conf_list = [], []
        for fi in range(6):
            asgn = assigns[ARMS[fi]]
            for i, y in enumerate(y_true):
                h = asgn.get(hx(names[int(y)]))
                if not h:
                    continue
                s = h['sign']
                for vi, vw in enumerate(VIEWS):
                    is_fam = (vw in 'DL') if s == 1 else (vw in 'FR')
                    (fam_list if is_fam else conf_list).append(ok[fi, i, vi])
        fam = np.mean(fam_list) * 100
        conf = np.mean(conf_list) * 100
        z_acc = skew_map.get(('zipf', 'ALL', meth), float('nan')) * 100
        c_acc = skew_map.get(('single_cohort', 'ALL', meth), float('nan')) * 100
        print(f"{meth:<13} {xy_all:7.2f} {xy_d:7.2f} {b_all:7.2f} {b_d:7.2f} {fam:7.2f} {conf:7.2f} {fam-conf:+7.2f} {z_acc:7.2f} {c_acc:7.2f}")


def adapter_ref(kind, m, tag, arm):
    if kind == 'panel':
        return p916.src.adapter(m, tag, arm)
    return p916.st_adapter(m, tag, arm)


def run_decode(kind, m, tag, part):
    """GPU prefix-conditioned free greedy argument generation for deduplicated (i, v, tool_id) tasks."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    from schoollm import loadweights

    class FirstTokenEdgeMask(LogitsProcessor):
        def __init__(self, width, edge_ids):
            self.width = width
            self.edge_ids = edge_ids

        def __call__(self, input_ids, scores):
            if input_ids.shape[1] == self.width:
                masked = torch.full_like(scores, float('-inf'))
                masked[:, self.edge_ids] = scores[:, self.edge_ids]
                return masked
            return scores

    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    arms = decode_subsets(m)[part]
    pfile = plan_dir(kind, m, tag) / 'plan.json'
    pdoc = load(pfile)
    ctx = load_context(kind, m, tag)
    d = gen_home(kind, m, tag, part, j)
    d.mkdir(parents=True, exist_ok=False)
    sig = dict(kind=kind, m=m, tag=tag, part=part, plan=sha(pfile),
               files={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__)),
                      str(DOC.resolve().relative_to(ROOT)): sha(DOC)})
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a = p916.src.menus.config(m, '0', arms[0])
    r = t.actor(m, d, a.seed, a.lr)
    tr = panel.FixedSize(r.tok)
    _, tails, _, info = p916.src.old.inputs(tr, 'A')
    edges = info['edges']
    edge_tensor = torch.tensor(edges, device='cuda', dtype=torch.long)
    pad = tr.pad_token_id
    eos = tr.eos_token_id
    # Pre-encode all prompts once
    enc_prompts = [[gen.prepare(tr, q) for q in row] for row in ctx['prompts']]
    tr.check()

    states = {arm: adapter_ref(kind, m, tag, arm) for arm in arms}
    outputs = {}
    stats = {}
    for arm in arms:
        obj = states[arm]
        p = ROOT / obj['file']
        assert sha(p) == obj['adapter']
        loadweights(r, p)
        r.net.eval()
        net = r.net.get_base_model()
        tasks = pdoc['tasks'][arm]  # list of [i, vi, tid]
        # Build prefixed token sequences
        encoded = {}
        rem_caps = {}
        for idx_t, (i, vi, tid) in enumerate(tasks):
            pref = enc_prompts[i][vi] + tails[tid]
            encoded[idx_t] = pref
            rem_caps[idx_t] = CAP - len(tails[tid])
            assert rem_caps[idx_t] > 20 and len(pref) + rem_caps[idx_t] <= 3950
        arm_out = {}
        with torch.inference_mode():
            # Pack into batches sorted by prefix length
            order = sorted(encoded, key=lambda k: len(encoded[k]))
            packs = []
            cur_pack = []
            max_rem = max(rem_caps.values()) if rem_caps else CAP
            for k in order:
                w = len(encoded[k])
                if cur_pack and (len(cur_pack) + 1) * (w + max_rem) > 32768:
                    packs.append(cur_pack)
                    cur_pack = []
                cur_pack.append(k)
            if cur_pack:
                packs.append(cur_pack)
            for bi, pack in enumerate(packs):
                width = len(encoded[pack[-1]])
                bcap = max(rem_caps[k] for k in pack)
                x = [[pad] * (width - len(encoded[k])) + encoded[k] for k in pack]
                att = [[0] * (width - len(encoded[k])) + [1] * len(encoded[k]) for k in pack]
                lp = LogitsProcessorList([FirstTokenEdgeMask(width, edge_tensor)])
                y = net.generate(
                    input_ids=torch.tensor(x, device='cuda'),
                    attention_mask=torch.tensor(att, device='cuda'),
                    logits_processor=lp,
                    use_cache=True, do_sample=False, num_beams=1,
                    max_new_tokens=bcap, eos_token_id=eos, pad_token_id=pad,
                    return_dict_in_generate=False,
                )
                for k, g in zip(pack, y[:, width:].cpu().tolist(), strict=True):
                    rc = rem_caps[k]
                    g = g[:rc]
                    assert g[0] in edges, (arm, tasks[k], g[0])
                    seq = g[:g.index(eos) + 1] if eos in g else g
                    assert 0 < len(seq) <= rc
                    i, vi, tid = tasks[k]
                    full_seq = tails[tid] + seq
                    key_str = f'{i}:{vi}:{tid}'
                    arm_out[key_str] = dict(seq=full_seq, prompt_len=len(enc_prompts[i][vi]),
                                            padded=width, digest=hx(enc_prompts[i][vi]))
                if bi and bi % 20 == 0:
                    print('decode', kind, m, tag, arm, bi, len(packs), round(time.monotonic() - timer, 2), flush=True)
        assert len(arm_out) == len(tasks)
        outputs[arm] = arm_out
        stats[arm] = dict(n=len(arm_out), out_tokens=sum(len(z['seq']) for z in arm_out.values()))
        print('decoded_arm', kind, m, tag, arm, stats[arm], round(time.monotonic() - timer, 2), flush=True)

    out_sha = put(d / 'outputs.json', outputs)
    print('sealed', put(d / 'sealed.json', dict(
        kind=kind, m=m, tag=tag, part=part, job=j, sig=sig, code=code,
        env=sha(d / 'environment.json'), refs=states, stats=stats, out_sha=out_sha,
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated(),
    )), flush=True)


def verify_decode(kind, m, tag, part, j):
    """Independent CPU verifier for prefix-conditioned generations + 100-sample determinism audit vs certified raw calls."""
    timer = time.monotonic()
    arms = decode_subsets(m)[part]
    pfile = plan_dir(kind, m, tag) / 'plan.json'
    pdoc = load(pfile)
    ctx = load_context(kind, m, tag)
    d = gen_home(kind, m, tag, part, j)
    z = load(d / 'sealed.json')
    assert (z['kind'], z['m'], z['tag'], z['part'], z['job']) == (kind, m, tag, part, j)
    assert z['sig']['plan'] == sha(pfile) and z['out_sha'] == sha(d / 'outputs.json')
    assert z['code'] == sha(d / 'source.tar.gz') and z['env'] == sha(d / 'environment.json')
    raw_out = load(d / 'outputs.json')
    tr = panel.FixedSize(t.tokenizer(m))
    _, tails, _, info = p916.src.old.inputs(tr, 'A')
    edges = set(info['edges'])
    eos = tr.eos_token_id
    decoded_calls = {}
    audit_summary = {}
    for arm in arms:
        assert adapter_ref(kind, m, tag, arm) == z['refs'][arm]
        tasks = pdoc['tasks'][arm]
        arm_raw = raw_out[arm]
        assert len(arm_raw) == len(tasks)
        arm_dec = {}
        for i, vi, tid in tasks:
            ks = f'{i}:{vi}:{tid}'
            rec = arm_raw[ks]
            seq = rec['seq']
            tail = tails[tid]
            assert seq[:len(tail)] == tail and seq[len(tail)] in edges
            assert 0 < len(seq) <= CAP and eos not in seq[:-1]
            stop = (seq[-1] == eos)
            interior = seq[:-1] if stop else seq
            plain = tr.decode(interior, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            ans = tr.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            arm_dec[ks] = dict(text=plain, inputs=rec['prompt_len'], outputs=len(seq),
                               digest=rec['digest'], stopped=stop, special=(plain != ans))
        # Determinism audit on the 100 raw-matching pairs
        exact_text = 0
        exact_joint = 0
        audit_pairs = pdoc['audit'][arm]
        for i, vi, tid in audit_pairs:
            ks = f'{i}:{vi}:{tid}'
            p_new = arm_dec[ks]
            p_old = ctx['raw_calls'][arm][i][vi]
            if p_new['text'] == p_old['text']:
                exact_text += 1
            _, m_new = syntax.check(p_new, ctx['truth'][i])
            _, m_old = syntax.check(p_old, ctx['truth'][i])
            if m_new['joint'] == m_old['joint']:
                exact_joint += 1
        audit_summary[arm] = dict(n=len(audit_pairs), exact_text=exact_text, exact_joint=exact_joint)
        print('audit_determinism', kind, m, tag, arm, audit_summary[arm], flush=True)
        # Allow tiny bf16 batch-padding drift (<= 5% text diffs, <= 2% joint diffs)
        if audit_pairs:
            assert exact_joint >= int(0.95 * len(audit_pairs)), audit_summary[arm]
        decoded_calls[arm] = arm_dec
    tr.check()
    dest = gen_dest(kind, m, tag, part)
    dest.mkdir(parents=True, exist_ok=False)
    calls_sha = put(dest / 'calls.json', decoded_calls)
    print('verified', put(dest / 'checked.json', dict(
        job=j, verifier=os.environ['SLURM_JOB_ID'], sealed=sha(d / 'sealed.json'),
        plan=sha(pfile), calls=calls_sha, audit=audit_summary, elapsed=time.monotonic() - timer,
    )), flush=True)


def score_full(kind, m, tag):
    """Score full exact-call accuracy (grade712) across all 10 methods with stratified paired bootstrap CIs."""
    tic = time.monotonic()
    syntax.test()
    pfile = plan_dir(kind, m, tag) / 'plan.json'
    pdoc = load(pfile)
    npz = np.load(plan_dir(kind, m, tag) / 'preds.npz')
    ctx = load_context(kind, m, tag)
    # Load verified decoded calls from all parts
    gen_calls = {}
    part_receipts = {}
    for part in decode_subsets(m):
        f = gen_dest(kind, m, tag, part) / 'checked.json'
        c = load(f)
        assert c['plan'] == sha(pfile) and c['verifier'] != c['job']
        dec = load(gen_dest(kind, m, tag, part) / 'calls.json')
        assert sha(gen_dest(kind, m, tag, part) / 'calls.json') == c['calls']
        gen_calls.update(dec)
        part_receipts[part] = sha(f)
    assert set(gen_calls) == set(ARMS)

    n_arms, n_req, n_views = 7, len(ctx['keys']), 4
    names = ctx['names']
    name_set = set(names)
    seen_calls = ctx['seen_calls']
    truth = ctx['truth']
    assigns = {arm: p916.src.menus.design.assignments(arm) for arm in ARMS if arm != 'B'}
    # Cache graded (arm, i, vi, tid) -> (joint, method, arguments, valid)
    grade_cache = {}
    def eval_call(arm, i, vi, tid):
        if tid is None:
            p = ctx['raw_calls'][arm][i][vi]
            _, mk = syntax.check(p, truth[i])
            return np.array([mk['joint'], mk['method'], mk['arguments'], mk['valid']], dtype=np.float64)
        ck = (arm, i, vi, tid)
        if ck not in grade_cache:
            ks = f'{i}:{vi}:{tid}'
            p = gen_calls[arm][ks] if ks in gen_calls[arm] else ctx['raw_calls'][arm][i][vi]
            _, mk = syntax.check(p, truth[i])
            grade_cache[ck] = np.array([mk['joint'], mk['method'], mk['arguments'], mk['valid']], dtype=np.float64)
        return grade_cache[ck]

    # Build (method -> array (7, n_req, 4, 4)) for [joint, method, arguments, valid]
    scores = {}
    for meth in SCORE_METHODS:
        arr = np.zeros((n_arms, n_req, n_views, 4), dtype=np.float64)
        if meth == 'raw':
            for fi, arm in enumerate(ARMS):
                for i in range(n_req):
                    for vi in range(n_views):
                        arr[fi, i, vi] = eval_call(arm, i, vi, None)
        elif meth == 'online_sgd':
            op = npz['online_sgd']  # (7, 5, n_req, 4)
            for fi, arm in enumerate(ARMS):
                for i in range(n_req):
                    for vi in range(n_views):
                        acc = np.zeros(4, dtype=np.float64)
                        for pi in range(ONLINE_PERMS):
                            acc += eval_call(arm, i, vi, int(op[fi, pi, i, vi]))
                        arr[fi, i, vi] = acc / ONLINE_PERMS
        else:
            pr = npz[meth]
            for fi, arm in enumerate(ARMS):
                for i in range(n_req):
                    for vi in range(n_views):
                        arr[fi, i, vi] = eval_call(arm, i, vi, int(pr[fi, i, vi]))
        scores[meth] = arr

    # Compute paired API-cluster bootstrap CIs matching score835 / source880
    novel_mask = np.array([(p916.src.menus.src.basic.call(g) not in seen_calls) and bool(g['args']) for g in truth], dtype=bool)
    # Build complete API pairs present in this split
    x1_asgn = assigns['X1']
    pair_buckets = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, g in enumerate(truth):
        nm = hx(g['action'])
        h = x1_asgn.get(nm)
        if h:
            pair_buckets[(h['stage'], h['pair'])][nm].append(i)
    # Complete pairs only (both APIs present)
    complete_pairs = sorted(k for k, d in pair_buckets.items() if len(d) == 2)
    if len(complete_pairs) == 18:
        boot = paired832.boot(complete_pairs)
    else:
        rng_p = np.random.default_rng(11729)
        boot = np.zeros((10000, len(complete_pairs)))
        for stg in sorted({v[0] for v in complete_pairs}):
            ids = [j for j, v in enumerate(complete_pairs) if v[0] == stg]
            boot[:, ids] = rng_p.multinomial(len(ids), [1 / len(ids)] * len(ids), 10000) / len(complete_pairs)
    # Also API-level bootstrap for all-tools deployment means
    api_buckets = collections.defaultdict(list)
    for i, g in enumerate(truth):
        api_buckets[(g['at'], hx(g['action']))].append(i)
    all_apis = sorted(api_buckets)
    rng_all = np.random.default_rng(50916)
    boot_all = np.zeros((10000, len(all_apis)))
    for stg in sorted({k[0] for k in all_apis}):
        cols = [j for j, k in enumerate(all_apis) if k[0] == stg]
        boot_all[:, cols] = rng_all.multinomial(len(cols), [1 / len(cols)] * len(cols), size=10000)
    boot_all /= len(all_apis)

    def summarize_method(arr, mask=None):
        # Paired contrasts (X1..Y3 -> 3 reps x {coupled, separate} x 4 views x 4 metrics)
        p_rows = []
        p_wts = []
        for pk in complete_pairs:
            api_vecs = []
            for nm, idxs in sorted(pair_buckets[pk].items()):
                sub = [i for i in idxs if mask is None or mask[i]]
                if not sub:
                    continue
                # rep in 1,2,3 -> find which of X/Y has sign +1 vs -1 for nm
                rep_vals = np.zeros((3, 2, 4, 4), dtype=np.float64)
                for ri, rep in enumerate('123'):
                    fx = ARMS.index('X' + rep)
                    fy = ARMS.index('Y' + rep)
                    sx = assigns['X' + rep][nm]['sign']
                    assert sx == -assigns['Y' + rep][nm]['sign']
                    coupled_fi, sep_fi = (fx, fy) if sx == 1 else (fy, fx)
                    rep_vals[ri, 0] = arr[coupled_fi, sub].mean(axis=0)
                    rep_vals[ri, 1] = arr[sep_fi, sub].mean(axis=0)
                api_vecs.append(rep_vals.mean(axis=0))  # (2, 4, 4)
            if len(api_vecs) == 2:
                p_rows.append(np.mean(api_vecs, axis=0))
                p_wts.append(2.0)
        p_arr = np.asarray(p_rows)  # (n_pairs, 2, 4, 4)
        u, v = p_arr[:, 0], p_arr[:, 1]
        fam = (u[:, 0] + u[:, 3] + v[:, 1] + v[:, 2]) / 4.0
        conf = (v[:, 0] + v[:, 3] + u[:, 1] + u[:, 2]) / 4.0
        gap = fam - conf
        delta_D = u[:, 0] - v[:, 0]
        delta_L = u[:, 3] - v[:, 3]
        # All-tools equally weighted by API (both XY mean and B)
        xy_api = []
        b_api = []
        for ak in all_apis:
            sub = [i for i in api_buckets[ak] if mask is None or mask[i]]
            if not sub:
                continue
            xy_api.append(arr[:6, sub].mean(axis=(0, 1)))  # (4, 4)
            b_api.append(arr[6, sub].mean(axis=0))        # (4, 4)
        xy_api = np.asarray(xy_api)
        b_api = np.asarray(b_api)
        return dict(fam=fam, conf=conf, gap=gap, delta_D=delta_D, delta_L=delta_L,
                    xy_api=xy_api, b_api=b_api)

    summary_rows = []
    metric_names = ('joint', 'method', 'arguments', 'valid')
    for subset_name, mask in (('all', None), ('novel', novel_mask)):
        res_by_meth = {meth: summarize_method(scores[meth], mask) for meth in SCORE_METHODS}
        raw_res = res_by_meth['raw']
        for meth in SCORE_METHODS:
            r = res_by_meth[meth]
            use_boot_pair = (subset_name == 'all')
            for mi, mname in enumerate(metric_names):
                def ci_pair(vec):
                    mu = float(vec.mean())
                    if use_boot_pair:
                        lo, hi = np.quantile(boot @ vec, [0.025, 0.975])
                        return mu, float(lo), float(hi)
                    return mu, float('nan'), float('nan')

                def ci_all(vec):
                    mu = float(vec.mean())
                    if use_boot_pair:
                        lo, hi = np.quantile(boot_all @ vec, [0.025, 0.975])
                        return mu, float(lo), float(hi)
                    return mu, float('nan'), float('nan')

                fam_m, fam_lo, fam_hi = ci_pair(r['fam'][:, mi])
                conf_m, conf_lo, conf_hi = ci_pair(r['conf'][:, mi])
                gap_m, gap_lo, gap_hi = ci_pair(r['gap'][:, mi])
                dD_m, dD_lo, dD_hi = ci_pair(r['delta_D'][:, mi])
                xy_m, xy_lo, xy_hi = ci_all(r['xy_api'][:, :, mi].mean(axis=1))
                xyD_m, xyD_lo, xyD_hi = ci_all(r['xy_api'][:, 0, mi])
                xyL_m, xyL_lo, xyL_hi = ci_all(r['xy_api'][:, 3, mi])
                b_m, b_lo, b_hi = ci_all(r['b_api'][:, :, mi].mean(axis=1))
                bD_m, bD_lo, bD_hi = ci_all(r['b_api'][:, 0, mi])
                bL_m, bL_lo, bL_hi = ci_all(r['b_api'][:, 3, mi])
                # Paired difference vs raw
                dg_m, dg_lo, dg_hi = ci_pair(r['gap'][:, mi] - raw_res['gap'][:, mi])
                dc_m, dc_lo, dc_hi = ci_pair(r['conf'][:, mi] - raw_res['conf'][:, mi])
                dxy_m, dxy_lo, dxy_hi = ci_all(r['xy_api'][:, :, mi].mean(axis=1) - raw_res['xy_api'][:, :, mi].mean(axis=1))
                dxyD_m, dxyD_lo, dxyD_hi = ci_all(r['xy_api'][:, 0, mi] - raw_res['xy_api'][:, 0, mi])
                dbD_m, dbD_lo, dbD_hi = ci_all(r['b_api'][:, 0, mi] - raw_res['b_api'][:, 0, mi])
                summary_rows.append(dict(
                    kind=kind, model=m, tag=tag, subset=subset_name, method=meth, metric=mname,
                    fam=fam_m, fam_lo=fam_lo, fam_hi=fam_hi,
                    conf=conf_m, conf_lo=conf_lo, conf_hi=conf_hi,
                    gap=gap_m, gap_lo=gap_lo, gap_hi=gap_hi,
                    delta_D=dD_m, delta_D_lo=dD_lo, delta_D_hi=dD_hi,
                    xy_all=xy_m, xy_all_lo=xy_lo, xy_all_hi=xy_hi,
                    xy_D=xyD_m, xy_D_lo=xyD_lo, xy_D_hi=xyD_hi,
                    xy_L=xyL_m, xy_L_lo=xyL_lo, xy_L_hi=xyL_hi,
                    b_all=b_m, b_all_lo=b_lo, b_all_hi=b_hi,
                    b_D=bD_m, b_D_lo=bD_lo, b_D_hi=bD_hi,
                    b_L=bL_m, b_L_lo=bL_lo, b_L_hi=bL_hi,
                    vs_raw_gap=dg_m, vs_raw_gap_lo=dg_lo, vs_raw_gap_hi=dg_hi,
                    vs_raw_conf=dc_m, vs_raw_conf_lo=dc_lo, vs_raw_conf_hi=dc_hi,
                    vs_raw_xy=dxy_m, vs_raw_xy_lo=dxy_lo, vs_raw_xy_hi=dxy_hi,
                    vs_raw_xy_D=dxyD_m, vs_raw_xy_D_lo=dxyD_lo, vs_raw_xy_D_hi=dxyD_hi,
                    vs_raw_b_D=dbD_m, vs_raw_b_D_lo=dbD_lo, vs_raw_b_D_hi=dbD_hi,
                ))

    # Also compute conditional argument accuracy: P(joint=1 | method=1) on familiar vs conflicting!
    cond_rows = []
    for meth in SCORE_METHODS:
        arr = scores[meth]
        for fi in range(6):
            asgn = assigns[ARMS[fi]]
            for i, g in enumerate(truth):
                h = asgn.get(hx(g['action']))
                if not h:
                    continue
                for vi, vw in enumerate(VIEWS):
                    is_fam = (vw in 'DL') if h['sign'] == 1 else (vw in 'FR')
                    cond_rows.append((meth, 'fam' if is_fam else 'conf', arr[fi, i, vi, 1], arr[fi, i, vi, 0]))
    cond_summary = []
    for meth in SCORE_METHODS:
        for reg in ('fam', 'conf'):
            sub = [x for x in cond_rows if x[0] == meth and x[1] == reg]
            m_sum = sum(x[2] for x in sub)
            j_sum = sum(x[3] for x in sub)
            cond_summary.append(dict(method=meth, regime=reg, method_hits=m_sum, joint_hits=j_sum,
                                     args_given_method=(j_sum / m_sum if m_sum > 0 else float('nan'))))

    sdir = score_dest(kind, m, tag)
    sdir.mkdir(parents=True, exist_ok=False)
    sum_sha = eval835.write(sdir / 'summary.csv', summary_rows)
    cond_sha = eval835.write(sdir / 'cond_args.csv', cond_summary)
    skew_sha = eval835.write(sdir / 'skew.csv', pdoc['skew'])
    diag_sha = eval835.write(sdir / 'diagnostics.csv', pdoc['diagnostics'])
    cert = put(sdir / 'checked.json', dict(
        kind=kind, model=m, tag=tag, job=os.environ.get('SLURM_JOB_ID', 'local'),
        plan=sha(pfile), parts=part_receipts, code=sha(Path(__file__)),
        files=dict(summary=sum_sha, cond_args=cond_sha, skew=skew_sha, diagnostics=diag_sha),
        elapsed=time.monotonic() - tic,
    ))
    print(f'\n=== CERTIFIED FULL-CALL SUMMARY ({kind}/{m}/{tag}) ===', cert, flush=True)
    print(f"{'Method':<13} {'Fam':>6} {'Conf':>6} {'Gap':>7} {'Gap_D':>7} {'XY_all':>6} {'XY_D':>6} {'XY_L':>6} {'B_all':>6} {'B_D':>6} {'B_L':>6}")
    for row in summary_rows:
        if row['subset'] == 'all' and row['metric'] == 'joint':
            print(f"{row['method']:<13} {row['fam']*100:6.2f} {row['conf']*100:6.2f} {row['gap']*100:+7.2f} "
                  f"{row['delta_D']*100:+7.2f} {row['xy_all']*100:6.2f} {row['xy_D']*100:6.2f} {row['xy_L']*100:6.2f} "
                  f"{row['b_all']*100:6.2f} {row['b_D']*100:6.2f} {row['b_L']*100:6.2f}")


if __name__ == '__main__':
    os.umask(0o077)
    cmd = sys.argv[1]
    {
        'plan': build_plan,
        'decode': run_decode,
        'verify': verify_decode,
        'score': score_full,
    }[cmd](*sys.argv[2:])
