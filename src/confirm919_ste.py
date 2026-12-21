"""Study 919 (STE): Locked independent confirmatory evaluation on the 2,307 untouched STE reserve requests.

Covers:
  - kind='xfamily': Cross-scale & cross-family generalization (olmo1, olmo7, olmo13, zd [Zephyr 7B Mistral])
    on frozen refit747/863 adapters (A1 list access, O1 list order; 2 displays: b=0, b=1).
  - kind='quad': Full 4-display (D/F/R/L) olmo7 generalization on frozen 834A (also 910 branch 0),
    842O, 910T2, 910U2, and (if selected in preregistration) frozen 918 weight-space adapters.

Untouched reserve (2,307 requests across 48/50 tools, natural uneven counts 1..78/tool) is strictly
disjoint from all 4,365 development requests used in Studies 710, 745, and 878.
"""
import sqlite3, os, sys, collections, itertools, math, time, json, csv
import numpy as np
import new878
import input863 as i863
import read864 as r864
import probe916 as p916
import calibrate916 as cal916
import grade712 as syntax
import paired832
import calweight918 as w918
from probe916 import ROOT, Path, sha, hx, put, load, trie, panel, t, gen, ARMS, VIEWS

DOC = ROOT / 'notes/919_confirmatory_pre.md'
OUT = ROOT / 'results/program/919/ste'
NEUTRAL = ('N/A', '', '[MASK]')
METHODS919 = ('raw', 'raw_name', 'blank', 'arch_mean', 'arch_prior', 'batch_prior', 'oracle_name')
AUDIT_REUSE = 100
CAP = 160


def reserve_records():
    """Return the exact 2,307 untouched STE reserve records disjoint from 710 + 745 + 878."""
    rows, cat, _ = new878.original.src.gather()
    assert new878.hx(rows) == load(new878.original.CERT)['data']
    assert new878.hx(cat) == load(new878.original.CERT)['ids']
    past = [{x['key'] for i in range(4) for x in new878.original.fetch(kind, i)} for kind in ('fit', 'public')]
    past.append({x['key'] for x in new878.prior.fetch('questions')})
    used = set.union(*past)
    assert len(used) == 3169
    n878 = set()
    for k in ('one', 'two', 'end'):
        n878 |= {x['key'] for x in new878.questions(k)}
    assert len(n878) == 1196 and not (used & n878)
    rem = [x for x in rows if x['key'] not in used and x['key'] not in n878]
    assert len(rem) == 2307
    # Verify zero normalized-question leakage against all 4,365 used requests
    used_all = used | n878
    used_norm = {new878.normal(x['q']) for x in rows if x['key'] in used_all}
    rem_norm = {new878.normal(x['q']) for x in rem}
    assert len(rem_norm) == 2307 and not (used_norm & rem_norm)
    rem.sort(key=lambda r: hx(['reserve919', r['key']]))
    tasks = [dict(key=x['key'], q=x['q']) for x in rem]
    truth = [{k: x[k] for k in ('key', 'action', 'args', 'at')} for x in rem]
    return tasks, truth


def parts_for(kind, m, tag):
    if kind == 'xfamily':
        if m == 'olmo1':
            return {'0': list(ARMS)}
        if m in ('olmo7', 'zd'):
            return {'1': list(ARMS[:4]), '2': list(ARMS[4:])}
        assert m == 'olmo13'
        return {'1': list(ARMS[:2]), '2': list(ARMS[2:4]), '3': list(ARMS[4:])}
    assert kind == 'quad' and m == 'olmo7'
    return {'1': list(ARMS[:2]), '2': list(ARMS[2:4]), '3': list(ARMS[4:])}


def views_for(kind):
    return ('0', '1') if kind == 'xfamily' else VIEWS


def token_spec(tok, m, kind_char):
    """Return canonical tool names, tails, edges using input863z for SentencePiece zd."""
    proto = r864.protocol(m)
    _, tails, _, info = proto.inputs(tok, kind_char)
    names = i863.stream.old.state(3)[0]
    assert info['names'] == list(map(hx, names)) and info['tails'] == hx(tails)
    return names, tails, info['edges'], info


def build_prompts(kind, m, tag, tasks):
    """Build reserve (N x V), archive (100 x V), and blank (3 x V) prompt strings + archive labels."""
    names = i863.stream.old.state(3)[0]
    store = sorted(i863.stream.train.memory(3), key=lambda x: x['key'])
    assert len(store) == 100 and collections.Counter(x['action'] for x in store) == {nm: 2 for nm in names}
    arch_labels = [names.index(x['action']) for x in store]
    vws = views_for(kind)
    if kind == 'xfamily':
        assert tag in ('A1', 'O1')
        kch = tag[0]
        def render(q, vw):
            return i863.stream.render(kch, 3, q, int(vw))
    else:
        assert kind == 'quad'
        s = 'O' if tag == '842O' else 'A'
        def render(q, vw):
            return p916.safe_message(s, q, vw)
    res_msgs = [[render(x['q'], vw) for vw in vws] for x in tasks]
    arch_msgs = [[render(x['q'], vw) for vw in vws] for x in store]
    blank_msgs = [[render(q, vw) for vw in vws] for q in NEUTRAL]
    return dict(names=names, views=vws, res_msgs=res_msgs, arch_msgs=arch_msgs,
                blank_msgs=blank_msgs, arch_labels=arch_labels,
                arch_keys=[x['key'] for x in store])


def adapter_ref(kind, m, tag, arm):
    if kind == 'xfamily':
        cert = load(i863.loc(m))
        rec = cert['models'][tag][arm]
        p = ROOT / rec['file']
        assert sha(p) == rec['adapter']
        return dict(file=rec['file'], adapter=rec['adapter'], proof=rec['check'],
                    seed=i863.stream.SEEDS[tag[1]])
    assert kind == 'quad' and m == 'olmo7'
    if tag == '834A':
        return p916.src.adapter('olmo7', 'A', arm)
    if tag == '842O':
        return p916.src.adapter('olmo7', 'O', arm)
    if tag in ('910T2', '910U2'):
        return p916.st_adapter('olmo7', tag[3:], arm)
    if tag.startswith('918_'):
        variant = tag[4:]
        part = '1' if arm in w918.subsets('olmo7')['1'] else '2'
        chk_file = w918.dest('olmo7', variant, part) / 'checked.json'
        chk = load(chk_file)
        d = w918.home('olmo7', variant, part, chk['job'])
        z = load(d / 'sealed.json')
        p = d / f'{arm}.safetensors'
        assert sha(p) == z['adapters'][arm] and sha(d / 'sealed.json') == chk['sealed']
        return dict(file=str(p.relative_to(ROOT)), adapter=z['adapters'][arm],
                    proof=sha(chk_file), seed=p916.src.menus.config('olmo7', '0', arm).seed)
    raise ValueError((kind, m, tag, arm))


def raw_home(kind, m, tag, part, j):
    return ROOT / 'runs' / f'c919_raw_{kind}_{m}_{tag}_{part}_{j}'


def raw_dest(kind, m, tag, part):
    return OUT / 'raw' / kind / m / tag / part


def plan_dest(kind, m, tag):
    return OUT / 'plan' / kind / m / tag


def cal_home(kind, m, tag, part, j):
    return ROOT / 'runs' / f'c919_cal_{kind}_{m}_{tag}_{part}_{j}'


def cal_dest(kind, m, tag, part):
    return OUT / 'cal' / kind / m / tag / part


def score_dest(kind, m, tag):
    return OUT / 'score' / kind / m / tag


def raw_matches_prefix(tok, p, tail, edges):
    if not p['stopped'] or p['special']:
        return False
    ids = tok.encode(p['text'], add_special_tokens=False)
    return len(ids) > len(tail) and ids[:len(tail)] == tail and ids[len(tail)] in edges


def inspect_block(x, arms, n_prompts):
    assert x.shape == (len(arms), n_prompts, 50) and np.isfinite(x).all() and float(x.max()) < 1e-5
    probs = np.exp(x.astype(np.float64)).sum(axis=-1)
    assert float(probs.min()) > 0.0 and float(probs.max()) <= 1.0001, (float(probs.min()), float(probs.max()))
    return {a: dict(min=float(p.min()), mean=float(p.mean()), max=float(p.max()))
            for a, p in zip(arms, probs, strict=True)}


def preflight():
    """Verify calibration/grading unit tests, reserve disjointness, adapter integrity, and zd SentencePiece prefix match on certified 747 dev calls."""
    cal916.test()
    syntax.test()
    tasks, _ = reserve_records()
    assert len(tasks) == 2307
    print('reserve_disjoint_ok:', len(tasks), flush=True)
    # Check xfamily token specs + adapter hashes + SentencePiece prefix check on certified dev 747 calls (NOT reserve!)
    for m in ('olmo1', 'olmo7', 'olmo13', 'zd'):
        tr = panel.FixedSize(t.tokenizer(m))
        for tag in ('A1', 'O1'):
            names, tails, edges, info = token_spec(tr, m, tag[0])
            edge_set = set(edges)
            for arm in ARMS:
                _ = adapter_ref('xfamily', m, tag, arm)
            # Check raw_matches_prefix on certified dev 747 calls for B
            dev_calls_file = ROOT / 'results/program/747' / m / tag / 'B/calls.json'
            if dev_calls_file.is_file():
                dev_calls = load(dev_calls_file)[-1]['proposals']
                name_to_idx = {nm: i for i, nm in enumerate(names)}
                valid_n = 0
                match_n = 0
                for k, p in list(dev_calls.items())[:200]:
                    txt = p['text']
                    nm = txt.split(' ', 1)[0]
                    if nm in name_to_idx and p['stopped'] and not p['special']:
                        valid_n += 1
                        if raw_matches_prefix(tr, p, tails[name_to_idx[nm]], edge_set):
                            match_n += 1
                assert valid_n > 50 and match_n / valid_n >= 0.98, (m, tag, match_n, valid_n)
                print(f'dev_prefix_match_ok {m} {tag}: {match_n}/{valid_n}', flush=True)
        # Verify gen.prepare matches chat encoding
        sample_msg = i863.stream.render('A', 3, 'Check weather in Atlanta', 1)
        assert gen.prepare(tr, sample_msg) == tr.encode(gen.chat(tr, sample_msg), add_special_tokens=False)
        tr.check()
        print('xfamily_preflight_ok', m, flush=True)
    # Check quad adapters (834A, 842O, 910T2, 910U2)
    for tag in ('834A', '842O', '910T2', '910U2'):
        for arm in ARMS:
            _ = adapter_ref('quad', 'olmo7', tag, arm)
        print('quad_preflight_ok', tag, flush=True)
    print('ALL 919 STE PREFLIGHT PASSED', flush=True)


def run_raw_probe(kind, m, tag, part):
    """GPU Phase 1: Single adapter load per arm -> trie logp (reserve+archive+blank) + raw unconstrained greedy decoding on 2,307 reserve."""
    import torch
    from schoollm import loadweights
    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    arms = parts_for(kind, m, tag)[part]
    tasks, _ = reserve_records()
    pb = build_prompts(kind, m, tag, tasks)
    n_res = len(tasks)
    n_views = len(pb['views'])
    kch = tag[0] if kind == 'xfamily' else ('O' if tag == '842O' else 'A')
    d = raw_home(kind, m, tag, part, j)
    d.mkdir(parents=True, exist_ok=False)
    sig = dict(kind=kind, m=m, tag=tag, part=part,
               files={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__)),
                      str(DOC.resolve().relative_to(ROOT)): sha(DOC)})
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    ref0 = adapter_ref(kind, m, tag, arms[0])
    r = t.actor(m, d, ref0['seed'], 1e-4)
    tr = panel.FixedSize(r.tok)
    names, tails, edges, info = token_spec(tr, m, kch)

    # Flatten prompts for trie probing: reserve (n_res * V) + archive (100 * V) + blank (3 * V)
    flat_res = [pb['res_msgs'][i][vi] for i in range(n_res) for vi in range(n_views)]
    flat_arch = [pb['arch_msgs'][i][vi] for i in range(100) for vi in range(n_views)]
    flat_blank = [pb['blank_msgs'][i][vi] for i in range(len(NEUTRAL)) for vi in range(n_views)]
    all_msgs = flat_res + flat_arch + flat_blank
    seq = [gen.prepare(tr, q) for q in all_msgs]
    assert max(map(len, seq)) + sum(map(len, tails)) < 3980
    groups = list(trie.groups(seq, tails))
    # Deduplicated dict for gen.greedy on reserve prompts only
    res_dict = {}
    res_links = []
    for i in range(n_res):
        row = []
        for vi in range(n_views):
            q = pb['res_msgs'][i][vi]
            h = hx(q)
            assert res_dict.setdefault(h, q) == q
            row.append(h)
        res_links.append(row)
    tr.check()
    gen_budget = 20480 if m == 'olmo13' else 32768

    refs = {}
    checks = {}
    logp_list = []
    raw_outputs = {}
    layout = trie.program(tails, edges)
    for arm in arms:
        obj = adapter_ref(kind, m, tag, arm)
        refs[arm] = obj
        p = ROOT / obj['file']
        assert sha(p) == obj['adapter']
        loadweights(r, p)
        r.net.eval()
        with torch.inference_mode():
            if not checks:
                checks[arm] = trie.test(r, seq[:400], tails, info, layout)
            scores = torch.full((len(seq), 50), float('nan'), device='cuda', dtype=torch.float32)
            for bi, b in enumerate(groups):
                scores[b] = trie.compute(r, [seq[k] for k in b], layout, (not checks) and (bi == 0))
            z = scores.cpu().numpy()
            logp_list.append(z)
        outs = gen.greedy(r, res_dict, cap=CAP, budget=gen_budget)
        raw_outputs[arm] = outs
        print(f'raw_probe {kind}/{m}/{tag}/{part} {arm}: trie={round(time.monotonic()-timer, 1)}s n_raw={len(outs)}', flush=True)

    x = np.stack(logp_list)
    n_r = n_res * n_views
    n_a = 100 * n_views
    res_arr = x[:, :n_r, :].reshape(len(arms), n_res, n_views, 50)
    arch_arr = x[:, n_r:n_r + n_a, :].reshape(len(arms), 100, n_views, 50)
    blank_arr = x[:, n_r + n_a:, :].reshape(len(arms), len(NEUTRAL), n_views, 50)
    stats = inspect_block(x, arms, len(all_msgs))
    np.save(d / 'res_logp.npy', res_arr, allow_pickle=False)
    np.save(d / 'arch_logp.npy', arch_arr, allow_pickle=False)
    np.save(d / 'blank_logp.npy', blank_arr, allow_pickle=False)
    raw_sha = put(d / 'raw_outputs.json', raw_outputs)
    meta = dict(n_res=n_res, n_views=n_views, views=list(pb['views']), arms=arms,
                edges=edges, lengths=info['lengths'], res_links_sha=hx(res_links),
                inputs_sha=hx(seq), fee=trie.costs(seq, tails, groups))
    print('sealed', put(d / 'sealed.json', dict(
        kind=kind, m=m, tag=tag, part=part, job=j, sig=sig, code=code,
        env=sha(d / 'environment.json'), refs=refs, checks=checks, stats=stats, meta=meta,
        res_sha=sha(d / 'res_logp.npy'), arch_sha=sha(d / 'arch_logp.npy'),
        blank_sha=sha(d / 'blank_logp.npy'), raw_sha=raw_sha,
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated(),
    )), flush=True)


def verify_raw(kind, m, tag, part, j):
    """Independent CPU verification of raw_probe outputs + decoding raw calls."""
    timer = time.monotonic()
    arms = parts_for(kind, m, tag)[part]
    tasks, _ = reserve_records()
    pb = build_prompts(kind, m, tag, tasks)
    n_res = len(tasks)
    n_views = len(pb['views'])
    d = raw_home(kind, m, tag, part, j)
    z = load(d / 'sealed.json')
    assert (z['kind'], z['m'], z['tag'], z['part'], z['job']) == (kind, m, tag, part, j)
    assert z['code'] == sha(d / 'source.tar.gz') and z['env'] == sha(d / 'environment.json')
    assert z['res_sha'] == sha(d / 'res_logp.npy') and z['arch_sha'] == sha(d / 'arch_logp.npy')
    assert z['blank_sha'] == sha(d / 'blank_logp.npy') and z['raw_sha'] == sha(d / 'raw_outputs.json')
    res_arr = np.load(d / 'res_logp.npy', allow_pickle=False)
    arch_arr = np.load(d / 'arch_logp.npy', allow_pickle=False)
    blank_arr = np.load(d / 'blank_logp.npy', allow_pickle=False)
    assert res_arr.shape == (len(arms), n_res, n_views, 50)
    assert arch_arr.shape == (len(arms), 100, n_views, 50)
    assert blank_arr.shape == (len(arms), len(NEUTRAL), n_views, 50)
    x = np.concatenate([res_arr.reshape(len(arms), -1, 50),
                        arch_arr.reshape(len(arms), -1, 50),
                        blank_arr.reshape(len(arms), -1, 50)], axis=1)
    assert inspect_block(x, arms, x.shape[1]) == z['stats']
    for arm, chks in z['checks'].items():
        for nm, r in zip(('direct', 'reversed'), chks, strict=True):
            assert r['test'] == nm and r['checked'] == 200 and r['mean'] < 0.1 and r['maximum'] < 0.65

    tr = panel.FixedSize(t.tokenizer(m))
    res_dict = {}
    for i in range(n_res):
        for vi in range(n_views):
            q = pb['res_msgs'][i][vi]
            res_dict[hx(q)] = q
    raw_outputs = load(d / 'raw_outputs.json')
    calls = {}
    for arm in arms:
        assert adapter_ref(kind, m, tag, arm) == z['refs'][arm]
        arm_out = raw_outputs[arm]
        assert set(arm_out) == set(res_dict)
        arm_calls = {}
        for h, msg in res_dict.items():
            rec = arm_out[h]
            ans = gen.check(tr, msg, rec, CAP)
            assert rec['padded'] + CAP <= 3950
            stop = (rec['seq'][-1] == tr.eos_token_id)
            interior = rec['seq'][:-1] if stop else rec['seq']
            plain = tr.decode(interior, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            arm_calls[h] = dict(text=plain, inputs=rec['tokens'], outputs=len(rec['seq']),
                                digest=rec['digest'], stopped=stop, special=(plain != ans))
        calls[arm] = arm_calls
    tr.check()
    dest = raw_dest(kind, m, tag, part)
    dest.mkdir(parents=True, exist_ok=False)
    calls_sha = put(dest / 'calls.json', calls)
    print('verified_raw', put(dest / 'checked.json', dict(
        job=j, verifier=os.environ['SLURM_JOB_ID'], sealed=sha(d / 'sealed.json'),
        res_sha=z['res_sha'], arch_sha=z['arch_sha'], blank_sha=z['blank_sha'],
        calls=calls_sha, elapsed=time.monotonic() - timer,
    )), flush=True)


def load_verified_raw(kind, m, tag):
    """Merge verified raw_probe parts across all 7 arms."""
    tasks, truth = reserve_records()
    pb = build_prompts(kind, m, tag, tasks)
    n_res = len(tasks)
    n_views = len(pb['views'])
    res_parts, arch_parts, blank_parts = {}, {}, {}
    raw_calls = {}
    receipts = {}
    for part, arms in parts_for(kind, m, tag).items():
        chk_f = raw_dest(kind, m, tag, part) / 'checked.json'
        chk = load(chk_f)
        d = raw_home(kind, m, tag, part, chk['job'])
        assert sha(d / 'sealed.json') == chk['sealed'] and chk['verifier'] != chk['job']
        r_a = np.load(d / 'res_logp.npy', allow_pickle=False).astype(np.float64)
        a_a = np.load(d / 'arch_logp.npy', allow_pickle=False).astype(np.float64)
        b_a = np.load(d / 'blank_logp.npy', allow_pickle=False).astype(np.float64)
        c_d = load(raw_dest(kind, m, tag, part) / 'calls.json')
        assert sha(raw_dest(kind, m, tag, part) / 'calls.json') == chk['calls']
        for idx, arm in enumerate(arms):
            res_parts[arm] = r_a[idx]
            arch_parts[arm] = a_a[idx]
            blank_parts[arm] = b_a[idx]
            raw_calls[arm] = c_d[arm]
        receipts[part] = sha(chk_f)
    res_logp = np.stack([res_parts[a] for a in ARMS])
    arch_logp = np.stack([arch_parts[a] for a in ARMS])
    blank_logp = np.stack([blank_parts[a] for a in ARMS])
    name_to_idx = {nm: i for i, nm in enumerate(pb['names'])}
    y_true = np.array([name_to_idx[x['action']] for x in truth], dtype=np.int64)
    # Build per-request raw_grid[arm][i][vi]
    raw_grid = {}
    for arm in ARMS:
        raw_grid[arm] = [[raw_calls[arm][hx(pb['res_msgs'][i][vi])] for vi in range(n_views)] for i in range(n_res)]
    seen_calls = {p916.src.menus.src.basic.call(x) for x in p916.src.menus.src.old.state(3)[1]}
    return dict(tasks=tasks, truth=truth, y_true=y_true, pb=pb, res_logp=res_logp,
                arch_logp=arch_logp, blank_logp=blank_logp, raw_grid=raw_grid,
                seen_calls=seen_calls, receipts=receipts)


def build_plan(kind, m, tag):
    """Compute locked calibration offsets (blank, arch_mean, arch_prior, batch_prior) and deduplicated prefix-decode tasks."""
    tic = time.monotonic()
    ctx = load_verified_raw(kind, m, tag)
    tr = panel.FixedSize(t.tokenizer(m))
    kch = tag[0] if kind == 'xfamily' else ('O' if tag == '842O' else 'A')
    names, tails, edges, _ = token_spec(tr, m, kch)
    edge_set = set(edges)
    n_arms, n_res, n_views, n_tools = ctx['res_logp'].shape
    assert (n_arms, n_res, n_tools) == (7, 2307, 50)
    y_true = ctx['y_true']
    vws = ctx['pb']['views']

    offsets = {}
    preds = {meth: np.empty((n_arms, n_res, n_views), dtype=np.int64) for meth in METHODS919 if meth != 'raw'}
    diagnostics = []

    for fi, arm in enumerate(ARMS):
        offsets[arm] = {}
        for vi, vw in enumerate(vws):
            L_res = ctx['res_logp'][fi, :, vi, :]
            L_arch = ctx['arch_logp'][fi, :, vi, :]
            L_blank = ctx['blank_logp'][fi, :, vi, :]
            u_blank = cal916.fit_blank(L_blank)
            u_mean = cal916.fit_mean(L_arch)
            u_ap, err_ap = cal916.fit_prior(L_arch)
            u_bp, err_bp = cal916.fit_prior(L_res)
            u_map = dict(blank=u_blank, arch_mean=u_mean, arch_prior=u_ap, batch_prior=u_bp)
            offsets[arm][vw] = {k: v.tolist() for k, v in u_map.items()}
            preds['raw_name'][fi, :, vi] = L_res.argmax(axis=1)
            preds['oracle_name'][fi, :, vi] = y_true
            for k, u_vec in u_map.items():
                preds[k][fi, :, vi] = (L_res + u_vec[None, :]).argmax(axis=1)
            bp_norm = float(np.linalg.norm(u_bp)) + 1e-12
            diagnostics.append(dict(
                arm=arm, view=vw, err_arch_prior=err_ap, err_batch_prior=err_bp,
                norm_batch=bp_norm,
                cos_blank=float(np.dot(u_blank, u_bp) / ((np.linalg.norm(u_blank) + 1e-12) * bp_norm)),
                cos_arch_prior=float(np.dot(u_ap, u_bp) / ((np.linalg.norm(u_ap) + 1e-12) * bp_norm)),
            ))

    tasks_by_arm = {}
    audit_by_arm = {}
    counts = {}
    for fi, arm in enumerate(ARMS):
        needed = set()
        reusable = []
        raw_g = ctx['raw_grid'][arm]
        all_sel = set()
        for meth, arr in preds.items():
            for i in range(n_res):
                for vi in range(n_views):
                    all_sel.add((i, vi, int(arr[fi, i, vi])))
        for i, vi, tid in sorted(all_sel):
            if raw_matches_prefix(tr, raw_g[i][vi], tails[tid], edge_set):
                reusable.append((i, vi, tid))
            else:
                needed.add((i, vi, tid))
        rng = np.random.default_rng(int(hx(['audit919', kind, m, tag, arm])[:8], 16))
        aidx = sorted(rng.choice(len(reusable), size=min(AUDIT_REUSE, len(reusable)), replace=False).tolist()) if reusable else []
        apairs = [reusable[k] for k in aidx]
        for pair in apairs:
            needed.add(pair)
        tasks_by_arm[arm] = [list(x) for x in sorted(needed)]
        audit_by_arm[arm] = [list(x) for x in apairs]
        counts[arm] = dict(total_selected=len(all_sel), reusable=len(reusable),
                           to_generate=len(needed), audit=len(apairs))
        print(f'plan919 {kind}/{m}/{tag} {arm}: {counts[arm]}', flush=True)
    tr.check()

    pdir = plan_dest(kind, m, tag)
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez(pdir / 'preds.npz', **preds)
    plan_doc = dict(
        kind=kind, m=m, tag=tag, job=os.environ.get('SLURM_JOB_ID', 'local'),
        receipts=ctx['receipts'], offsets=offsets, tasks=tasks_by_arm, audit=audit_by_arm,
        counts=counts, diagnostics=diagnostics, preds_sha=sha(pdir / 'preds.npz'),
        code=sha(Path(__file__)), cal_code=sha(Path(cal916.__file__)),
        elapsed=time.monotonic() - tic,
    )
    h = put(pdir / 'plan.json', plan_doc)
    print('PLAN919 SEALED', kind, m, tag, h, round(time.monotonic() - tic, 2), flush=True)


def run_decode_cal(kind, m, tag, part):
    """GPU Phase 3: Prefix-conditioned free greedy JSON argument generation ONLY on changed tasks + 100-sample audit."""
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
    arms = parts_for(kind, m, tag)[part]
    pfile = plan_dest(kind, m, tag) / 'plan.json'
    pdoc = load(pfile)
    tasks, _ = reserve_records()
    pb = build_prompts(kind, m, tag, tasks)
    kch = tag[0] if kind == 'xfamily' else ('O' if tag == '842O' else 'A')
    d = cal_home(kind, m, tag, part, j)
    d.mkdir(parents=True, exist_ok=False)
    sig = dict(kind=kind, m=m, tag=tag, part=part, plan=sha(pfile),
               files={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__)),
                      str(DOC.resolve().relative_to(ROOT)): sha(DOC)})
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    ref0 = adapter_ref(kind, m, tag, arms[0])
    r = t.actor(m, d, ref0['seed'], 1e-4)
    tr = panel.FixedSize(r.tok)
    _, tails, edges, _ = token_spec(tr, m, kch)
    edge_tensor = torch.tensor(edges, device='cuda', dtype=torch.long)
    pad = tr.pad_token_id
    eos = tr.eos_token_id
    enc_prompts = [[gen.prepare(tr, q) for q in row] for row in pb['res_msgs']]
    tr.check()
    gen_budget = 20480 if m == 'olmo13' else 32768

    refs = {}
    outputs = {}
    stats = {}
    for arm in arms:
        obj = adapter_ref(kind, m, tag, arm)
        refs[arm] = obj
        p = ROOT / obj['file']
        assert sha(p) == obj['adapter']
        loadweights(r, p)
        r.net.eval()
        net = r.net.get_base_model()
        arm_tasks = pdoc['tasks'][arm]
        encoded = {}
        rem_caps = {}
        for idx_t, (i, vi, tid) in enumerate(arm_tasks):
            pref = enc_prompts[i][vi] + tails[tid]
            encoded[idx_t] = pref
            rem_caps[idx_t] = CAP - len(tails[tid])
            assert rem_caps[idx_t] > 20 and len(pref) + rem_caps[idx_t] <= 3950
        arm_out = {}
        with torch.inference_mode():
            order = sorted(encoded, key=lambda k: len(encoded[k]))
            packs = []
            cur_pack = []
            max_rem = max(rem_caps.values()) if rem_caps else CAP
            for k in order:
                w = len(encoded[k])
                if cur_pack and (len(cur_pack) + 1) * (w + max_rem) > gen_budget:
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
                    assert g[0] in edges, (arm, arm_tasks[k], g[0])
                    seq = g[:g.index(eos) + 1] if eos in g else g
                    assert 0 < len(seq) <= rc
                    i, vi, tid = arm_tasks[k]
                    full_seq = tails[tid] + seq
                    arm_out[f'{i}:{vi}:{tid}'] = dict(
                        seq=full_seq, prompt_len=len(enc_prompts[i][vi]),
                        padded=width, digest=hx(enc_prompts[i][vi]),
                    )
        assert len(arm_out) == len(arm_tasks)
        outputs[arm] = arm_out
        stats[arm] = dict(n=len(arm_out), out_tokens=sum(len(z['seq']) for z in arm_out.values()))
        print(f'decode_cal919 {kind}/{m}/{tag}/{part} {arm}: {stats[arm]} {round(time.monotonic()-timer, 1)}s', flush=True)

    out_sha = put(d / 'outputs.json', outputs)
    print('sealed', put(d / 'sealed.json', dict(
        kind=kind, m=m, tag=tag, part=part, job=j, sig=sig, code=code,
        env=sha(d / 'environment.json'), refs=refs, stats=stats, out_sha=out_sha,
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated(),
    )), flush=True)


def verify_cal(kind, m, tag, part, j):
    """Independent CPU verifier for prefix-conditioned calibrated generations + 100-sample determinism audit."""
    timer = time.monotonic()
    arms = parts_for(kind, m, tag)[part]
    pfile = plan_dest(kind, m, tag) / 'plan.json'
    pdoc = load(pfile)
    ctx = load_verified_raw(kind, m, tag)
    d = cal_home(kind, m, tag, part, j)
    z = load(d / 'sealed.json')
    assert (z['kind'], z['m'], z['tag'], z['part'], z['job']) == (kind, m, tag, part, j)
    assert z['sig']['plan'] == sha(pfile) and z['out_sha'] == sha(d / 'outputs.json')
    assert z['code'] == sha(d / 'source.tar.gz') and z['env'] == sha(d / 'environment.json')
    raw_out = load(d / 'outputs.json')
    tr = panel.FixedSize(t.tokenizer(m))
    kch = tag[0] if kind == 'xfamily' else ('O' if tag == '842O' else 'A')
    _, tails, edges, _ = token_spec(tr, m, kch)
    edge_set = set(edges)
    eos = tr.eos_token_id
    decoded_calls = {}
    audit_summary = {}
    for arm in arms:
        assert adapter_ref(kind, m, tag, arm) == z['refs'][arm]
        arm_tasks = pdoc['tasks'][arm]
        arm_raw = raw_out[arm]
        assert len(arm_raw) == len(arm_tasks)
        arm_dec = {}
        for i, vi, tid in arm_tasks:
            ks = f'{i}:{vi}:{tid}'
            rec = arm_raw[ks]
            seq = rec['seq']
            tail = tails[tid]
            assert seq[:len(tail)] == tail and seq[len(tail)] in edge_set
            assert 0 < len(seq) <= CAP and eos not in seq[:-1]
            stop = (seq[-1] == eos)
            interior = seq[:-1] if stop else seq
            plain = tr.decode(interior, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            ans = tr.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            arm_dec[ks] = dict(text=plain, inputs=rec['prompt_len'], outputs=len(seq),
                               digest=rec['digest'], stopped=stop, special=(plain != ans))
        exact_text = 0
        exact_joint = 0
        apairs = pdoc['audit'][arm]
        for i, vi, tid in apairs:
            ks = f'{i}:{vi}:{tid}'
            p_new = arm_dec[ks]
            p_old = ctx['raw_grid'][arm][i][vi]
            if p_new['text'] == p_old['text']:
                exact_text += 1
            _, m_new = syntax.check(p_new, ctx['truth'][i])
            _, m_old = syntax.check(p_old, ctx['truth'][i])
            if m_new['joint'] == m_old['joint']:
                exact_joint += 1
        audit_summary[arm] = dict(n=len(apairs), exact_text=exact_text, exact_joint=exact_joint)
        print('audit919_det', kind, m, tag, arm, audit_summary[arm], flush=True)
        if apairs:
            assert exact_joint >= int(0.95 * len(apairs)), audit_summary[arm]
        decoded_calls[arm] = arm_dec
    tr.check()
    dest = cal_dest(kind, m, tag, part)
    dest.mkdir(parents=True, exist_ok=False)
    calls_sha = put(dest / 'calls.json', decoded_calls)
    print('verified_cal', put(dest / 'checked.json', dict(
        job=j, verifier=os.environ['SLURM_JOB_ID'], sealed=sha(d / 'sealed.json'),
        plan=sha(pfile), calls=calls_sha, audit=audit_summary, elapsed=time.monotonic() - timer,
    )), flush=True)


def write_csv(path, rows):
    assert rows
    cols = list(rows[0].keys())
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return sha(path)


def score_panel(kind, m, tag):
    """Score full exact-call accuracy on 2,307 untouched STE reserve: equal-tool AND natural-traffic (request-weighted)."""
    tic = time.monotonic()
    syntax.test()
    pfile = plan_dest(kind, m, tag) / 'plan.json'
    pdoc = load(pfile)
    npz = np.load(plan_dest(kind, m, tag) / 'preds.npz')
    ctx = load_verified_raw(kind, m, tag)
    gen_calls = {}
    part_receipts = {}
    for part in parts_for(kind, m, tag):
        f = cal_dest(kind, m, tag, part) / 'checked.json'
        c = load(f)
        assert c['plan'] == sha(pfile) and c['verifier'] != c['job']
        dec = load(cal_dest(kind, m, tag, part) / 'calls.json')
        assert sha(cal_dest(kind, m, tag, part) / 'calls.json') == c['calls']
        gen_calls.update(dec)
        part_receipts[part] = sha(f)
    assert set(gen_calls) == set(ARMS)

    n_arms = 7
    n_res = len(ctx['tasks'])
    vws = ctx['pb']['views']
    n_views = len(vws)
    truth = ctx['truth']
    seen_calls = ctx['seen_calls']
    if kind == 'xfamily':
        assigns = {arm: i863.stream.train.assignments(arm) for arm in ARMS if arm != 'B'}
    else:
        assigns = {arm: p916.src.menus.design.assignments(arm) for arm in ARMS if arm != 'B'}

    grade_cache = {}
    def eval_call(arm, i, vi, tid):
        if tid is None:
            p = ctx['raw_grid'][arm][i][vi]
            _, mk = syntax.check(p, truth[i])
            return np.array([mk['joint'], mk['method'], mk['arguments'], mk['valid']], dtype=np.float64)
        ck = (arm, i, vi, tid)
        if ck not in grade_cache:
            ks = f'{i}:{vi}:{tid}'
            p = gen_calls[arm][ks] if ks in gen_calls[arm] else ctx['raw_grid'][arm][i][vi]
            _, mk = syntax.check(p, truth[i])
            grade_cache[ck] = np.array([mk['joint'], mk['method'], mk['arguments'], mk['valid']], dtype=np.float64)
        return grade_cache[ck]

    scores = {}
    for meth in METHODS919:
        arr = np.zeros((n_arms, n_res, n_views, 4), dtype=np.float64)
        if meth == 'raw':
            for fi, arm in enumerate(ARMS):
                for i in range(n_res):
                    for vi in range(n_views):
                        arr[fi, i, vi] = eval_call(arm, i, vi, None)
        else:
            pr = npz[meth]
            for fi, arm in enumerate(ARMS):
                for i in range(n_res):
                    for vi in range(n_views):
                        arr[fi, i, vi] = eval_call(arm, i, vi, int(pr[fi, i, vi]))
        scores[meth] = arr

    novel_mask = np.array([(p916.src.menus.src.basic.call(g) not in seen_calls) and bool(g['args']) for g in truth], dtype=bool)
    x1_asgn = assigns['X1']
    pair_buckets = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, g in enumerate(truth):
        nm = hx(g['action'])
        h = x1_asgn.get(nm)
        if h:
            pair_buckets[(h['stage'], h['pair'])][nm].append(i)
    complete_pairs = sorted(k for k, d in pair_buckets.items() if len(d) == 2)
    rng_p = np.random.default_rng(19919)
    boot_pair = np.zeros((10000, len(complete_pairs)))
    for stg in sorted({v[0] for v in complete_pairs}):
        ids = [j for j, v in enumerate(complete_pairs) if v[0] == stg]
        boot_pair[:, ids] = rng_p.multinomial(len(ids), [1 / len(ids)] * len(ids), 10000) / len(complete_pairs)

    api_buckets = collections.defaultdict(list)
    for i, g in enumerate(truth):
        api_buckets[(g['at'], hx(g['action']))].append(i)
    all_apis = sorted(api_buckets)
    rng_all = np.random.default_rng(50919)
    boot_all = np.zeros((10000, len(all_apis)))
    for stg in sorted({k[0] for k in all_apis}):
        cols = [j for j, k in enumerate(all_apis) if k[0] == stg]
        boot_all[:, cols] = rng_all.multinomial(len(cols), [1 / len(cols)] * len(cols), size=10000)
    boot_all /= len(all_apis)

    # Also request-weighted (natural uneven traffic) weights per API
    api_counts = np.array([len(api_buckets[ak]) for ak in all_apis], dtype=np.float64)
    nat_w = api_counts / api_counts.sum()

    def summarize(arr, mask=None):
        p_rows = []
        for pk in complete_pairs:
            api_vecs = []
            for nm, idxs in sorted(pair_buckets[pk].items()):
                sub = [i for i in idxs if mask is None or mask[i]]
                if not sub:
                    continue
                rep_vals = np.zeros((3, 2, n_views, 4), dtype=np.float64)
                for ri, rep in enumerate('123'):
                    fx = ARMS.index('X' + rep)
                    fy = ARMS.index('Y' + rep)
                    sx = assigns['X' + rep][nm]['sign']
                    assert sx == -assigns['Y' + rep][nm]['sign']
                    pos_fi, neg_fi = (fx, fy) if sx == 1 else (fy, fx)
                    rep_vals[ri, 0] = arr[pos_fi, sub].mean(axis=0)
                    rep_vals[ri, 1] = arr[neg_fi, sub].mean(axis=0)
                api_vecs.append(rep_vals.mean(axis=0))
            if len(api_vecs) == 2:
                p_rows.append(np.mean(api_vecs, axis=0))
        p_arr = np.asarray(p_rows)  # (n_pairs, 2, V, 4)
        u, v = p_arr[:, 0], p_arr[:, 1]
        if kind == 'xfamily':
            # u: rehearsed with b=1 (view idx 1), v: rehearsed with b=0 (view idx 0)
            fam = (u[:, 1] + v[:, 0]) / 2.0
            conf = (u[:, 0] + v[:, 1]) / 2.0
            delta_0 = v[:, 0] - u[:, 0]  # advantage on view 0 (hidden / reverse) when rehearsed with view 0
        else:
            fam = (u[:, 0] + u[:, 3] + v[:, 1] + v[:, 2]) / 4.0
            conf = (v[:, 0] + v[:, 3] + u[:, 1] + u[:, 2]) / 4.0
            delta_0 = u[:, 0] - v[:, 0]  # unaided D gap
        gap = fam - conf
        xy_api, b_api = [], []
        for ak in all_apis:
            sub = [i for i in api_buckets[ak] if mask is None or mask[i]]
            if not sub:
                continue
            xy_api.append(arr[:6, sub].mean(axis=(0, 1)))
            b_api.append(arr[6, sub].mean(axis=0))
        return dict(fam=fam, conf=conf, gap=gap, delta_0=delta_0,
                    xy_api=np.asarray(xy_api), b_api=np.asarray(b_api))

    summary_rows = []
    natural_rows = []
    metric_names = ('joint', 'method', 'arguments', 'valid')
    for subset_name, mask in (('all', None), ('novel', novel_mask)):
        res_by_meth = {meth: summarize(scores[meth], mask) for meth in METHODS919}
        raw_r = res_by_meth['raw']
        use_boot = (subset_name == 'all')
        for meth in METHODS919:
            r = res_by_meth[meth]
            for mi, mname in enumerate(metric_names):
                def ci_p(vec):
                    mu = float(vec.mean())
                    if use_boot:
                        lo, hi = np.quantile(boot_pair @ vec, [0.025, 0.975])
                        return mu, float(lo), float(hi)
                    return mu, float('nan'), float('nan')
                def ci_a(vec):
                    mu = float(vec.mean())
                    if use_boot:
                        lo, hi = np.quantile(boot_all @ vec, [0.025, 0.975])
                        return mu, float(lo), float(hi)
                    return mu, float('nan'), float('nan')
                fam_m, fam_lo, fam_hi = ci_p(r['fam'][:, mi])
                conf_m, conf_lo, conf_hi = ci_p(r['conf'][:, mi])
                gap_m, gap_lo, gap_hi = ci_p(r['gap'][:, mi])
                d0_m, d0_lo, d0_hi = ci_p(r['delta_0'][:, mi])
                xy_m, xy_lo, xy_hi = ci_a(r['xy_api'][:, :, mi].mean(axis=1))
                xy0_m, xy0_lo, xy0_hi = ci_a(r['xy_api'][:, 0, mi])
                xy1_m, xy1_lo, xy1_hi = ci_a(r['xy_api'][:, -1, mi])
                b_m, b_lo, b_hi = ci_a(r['b_api'][:, :, mi].mean(axis=1))
                b0_m, b0_lo, b0_hi = ci_a(r['b_api'][:, 0, mi])
                dg_m, dg_lo, dg_hi = ci_p(r['gap'][:, mi] - raw_r['gap'][:, mi])
                dc_m, dc_lo, dc_hi = ci_p(r['conf'][:, mi] - raw_r['conf'][:, mi])
                dxy_m, dxy_lo, dxy_hi = ci_a(r['xy_api'][:, :, mi].mean(axis=1) - raw_r['xy_api'][:, :, mi].mean(axis=1))
                dxy0_m, dxy0_lo, dxy0_hi = ci_a(r['xy_api'][:, 0, mi] - raw_r['xy_api'][:, 0, mi])
                summary_rows.append(dict(
                    kind=kind, model=m, tag=tag, subset=subset_name, method=meth, metric=mname,
                    n_pairs=len(r['fam']), n_apis=len(r['xy_api']),
                    fam=fam_m, fam_lo=fam_lo, fam_hi=fam_hi,
                    conf=conf_m, conf_lo=conf_lo, conf_hi=conf_hi,
                    gap=gap_m, gap_lo=gap_lo, gap_hi=gap_hi,
                    delta_0=d0_m, delta_0_lo=d0_lo, delta_0_hi=d0_hi,
                    xy_all=xy_m, xy_all_lo=xy_lo, xy_all_hi=xy_hi,
                    xy_0=xy0_m, xy_0_lo=xy0_lo, xy_0_hi=xy0_hi,
                    xy_last=xy1_m, xy_last_lo=xy1_lo, xy_last_hi=xy1_hi,
                    b_all=b_m, b_all_lo=b_lo, b_all_hi=b_hi,
                    b_0=b0_m, b_0_lo=b0_lo, b_0_hi=b0_hi,
                    vs_raw_gap=dg_m, vs_raw_gap_lo=dg_lo, vs_raw_gap_hi=dg_hi,
                    vs_raw_conf=dc_m, vs_raw_conf_lo=dc_lo, vs_raw_conf_hi=dc_hi,
                    vs_raw_xy=dxy_m, vs_raw_xy_lo=dxy_lo, vs_raw_xy_hi=dxy_hi,
                    vs_raw_xy_0=dxy0_m, vs_raw_xy_0_lo=dxy0_lo, vs_raw_xy_0_hi=dxy0_hi,
                ))
            if subset_name == 'all':
                # Request-weighted (natural uneven reserve traffic) means!
                for mi, mname in enumerate(('joint', 'method')):
                    xy_nat = float(nat_w @ r['xy_api'][:, :, mi].mean(axis=1))
                    xy0_nat = float(nat_w @ r['xy_api'][:, 0, mi])
                    b_nat = float(nat_w @ r['b_api'][:, :, mi].mean(axis=1))
                    b0_nat = float(nat_w @ r['b_api'][:, 0, mi])
                    natural_rows.append(dict(
                        kind=kind, model=m, tag=tag, method=meth, metric=mname,
                        xy_nat=xy_nat, xy_0_nat=xy0_nat, b_nat=b_nat, b_0_nat=b0_nat,
                    ))

    # Conditional argument accuracy P(joint | method_ok) on fam vs conf
    cond_rows = []
    for meth in METHODS919:
        arr = scores[meth]
        for reg in ('fam', 'conf'):
            mh, jh = 0.0, 0.0
            for fi in range(6):
                asgn = assigns[ARMS[fi]]
                for i, g in enumerate(truth):
                    h = asgn.get(hx(g['action']))
                    if not h:
                        continue
                    s = h['sign']
                    for vi, vw in enumerate(vws):
                        if kind == 'xfamily':
                            is_fam = (int(vw) == 1) if s == 1 else (int(vw) == 0)
                        else:
                            is_fam = (vw in 'DL') if s == 1 else (vw in 'FR')
                        if (reg == 'fam') == is_fam:
                            mh += arr[fi, i, vi, 1]
                            jh += arr[fi, i, vi, 0]
            cond_rows.append(dict(method=meth, regime=reg, method_hits=mh, joint_hits=jh,
                                  args_given_method=(jh / mh if mh > 0 else float('nan'))))

    sdir = score_dest(kind, m, tag)
    sdir.mkdir(parents=True, exist_ok=True)
    f_sum = write_csv(sdir / 'summary.csv', summary_rows)
    f_nat = write_csv(sdir / 'natural.csv', natural_rows)
    f_cond = write_csv(sdir / 'cond_args.csv', cond_rows)
    f_diag = write_csv(sdir / 'diagnostics.csv', pdoc['diagnostics'])
    stamp = put(sdir / 'checked.json', dict(
        kind=kind, model=m, tag=tag, job=os.environ.get('SLURM_JOB_ID', 'local'),
        n_reserve=n_res, n_complete_pairs=len(complete_pairs), n_apis=len(all_apis),
        n_novel=int(novel_mask.sum()),
        plan=sha(pfile), parts=part_receipts, raw=ctx['receipts'],
        files=dict(summary=f_sum, natural=f_nat, cond_args=f_cond, diagnostics=f_diag),
        elapsed=time.monotonic() - tic,
    ))
    print(f'=== CONFIRMATORY 919 STE {kind}/{m}/{tag} (n={n_res}, pairs={len(complete_pairs)}, apis={len(all_apis)}, novel={int(novel_mask.sum())}) ===')
    for r in summary_rows:
        if r['subset'] == 'all' and r['metric'] == 'joint':
            print(f"  {r['method']:12s} fam={r['fam']*100:5.2f} conf={r['conf']*100:5.2f} gap={r['gap']*100:+6.2f}[{r['gap_lo']*100:+6.2f},{r['gap_hi']*100:+6.2f}] d0={r['delta_0']*100:+6.2f} xy={r['xy_all']*100:5.2f} xy0={r['xy_0']*100:5.2f} b0={r['b_0']*100:5.2f}")
    print('NATURAL (request-weighted joint):')
    for r in natural_rows:
        if r['metric'] == 'joint':
            print(f"  {r['method']:12s} xy_nat={r['xy_nat']*100:5.2f} xy0_nat={r['xy_0_nat']*100:5.2f} b0_nat={r['b_0_nat']*100:5.2f}")
    print('SCORED919', kind, m, tag, stamp, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    cmd = sys.argv[1]
    {
        'preflight': preflight,
        'raw_probe': run_raw_probe,
        'verify_raw': verify_raw,
        'plan': build_plan,
        'decode_cal': run_decode_cal,
        'verify_cal': verify_cal,
        'score': score_panel,
    }[cmd](*sys.argv[2:])
