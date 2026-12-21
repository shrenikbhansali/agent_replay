"""Study 918: Weight-space archive prior calibration (full-call vs tool-name-only) evaluated with standard unconstrained greedy decoding."""
import sqlite3, os, sys, collections, itertools, math, time, json
import numpy as np
import probe916 as p916
import score835 as eval835
import grade712 as syntax
import paired832
import source880 as st_src
import schoollm as core
from probe916 import ROOT, Path, sha, hx, put, load, panel, t, gen, ARMS, VIEWS

DOC = ROOT / 'notes/918_pre.md'
OUT = ROOT / 'results/program/918'
VARIANTS = {
    'arch_sft_1ep': dict(epochs=1, head_only=False),
    'arch_sft_2ep': dict(epochs=2, head_only=False),
    'arch_head_1ep': dict(epochs=1, head_only=True),
    'arch_head_2ep': dict(epochs=2, head_only=True),
}
CAP = 160
LR = 1e-4


def subsets(m):
    assert m == 'olmo7'
    return {'1': ARMS[:4], '2': ARMS[4:]}


def home(m, variant, part, j):
    return ROOT / 'runs' / f'calweight918_{m}_{variant}_{part}_{j}'


def dest(m, variant, part):
    return OUT / 'run' / m / variant / part


def score_dest(m):
    return OUT / 'score' / m


def build_archive_lessons(tr, variant):
    """Build exact 400 archive (prompt, call) items across D, F, R, L with per-token loss masks and balanced 16-item batches."""
    cfg = VARIANTS[variant]
    names = p916.src.menus.src.old.state(3)[0]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    _, tails, _, info = p916.src.old.inputs(tr, 'A')
    edges = set(info['edges'])
    store = sorted(p916.src.menus.src.memory(3), key=lambda x: x['key'])
    assert len(store) == 100
    lessons = []
    head_lens = {}
    for x in store:
        target = p916.src.menus.src.basic.call(x)
        tid = name_to_idx[x['action']]
        tail = tails[tid]
        for v in VIEWS:
            k = f"{x['key']}.{v}"
            msg = p916.src.menus.src.basic.message(3, x['q'], v)
            lessons.append((k, msg, target))
            head_lens[k] = len(tail) + 1
    items = core.tokenize(tr, lessons)
    table = {x[0]: x for x in items}
    assert len(table) == 400
    masks = {}
    for k, _, tgt in items:
        hl = head_lens[k]
        assert tgt[hl - 1] in edges, (k, hl, tgt[:hl])
        if cfg['head_only']:
            masks[k] = [1.0] * hl + [0.0] * (len(tgt) - hl)
        else:
            masks[k] = [1.0] * len(tgt)
        assert len(masks[k]) == len(tgt) and sum(masks[k]) > 0
    # Build balanced 16-example steps (4 archive records x all 4 displays D, F, R, L per step!)
    steps = []
    for ep in range(cfg['epochs']):
        rec_keys = sorted([x['key'] for x in store], key=lambda u: hx(['cal918', variant, ep, u]))
        for start in range(0, 100, 4):
            chunk = rec_keys[start:start + 4]
            batch_keys = [f'{u}.{v}' for u in chunk for v in VIEWS]
            batch_keys.sort(key=lambda u: hx(['cal918_slot', variant, ep, start, u]))
            assert len(batch_keys) == 16
            steps.append(batch_keys)
    assert len(steps) == 25 * cfg['epochs']
    return table, masks, steps


def eval_prompts():
    """Return deduplicated prompt maps for 834 (800 x 4 = 3200) and 878 'end' (460 x 4 = 1840)."""
    u = p916.STUDIES['A']
    msgs834, routes834 = u.src.questions(u.config('olmo7', '0', 'B'), 3)
    truth834 = syntax.tape()
    keys834 = sorted(truth834)
    p834 = {}
    r834 = {}
    for k in keys834:
        r834[k] = {}
        for v in VIEWS:
            h = routes834[k][v]
            p834[h] = msgs834[h]
            r834[k][v] = h
    assert len(p834) == 3200
    msgs878, pairs878, proof878 = st_src.rollout('end')
    assert len(msgs878) == 1840
    # Combine into one prompt dict (keys are SHA-256 hashes, disjoint or identical prompts deduplicated!)
    all_msgs = dict(p834)
    for h, q in msgs878.items():
        assert all_msgs.setdefault(h, q) == q
    return all_msgs, r834, pairs878, hx(proof878)


def train_variant(r, table, masks, steps):
    import torch
    r.opt = None
    r.opt = torch.optim.AdamW(r.params, lr=LR, weight_decay=0.01, fused=True)
    r.net.train()
    trace = []
    for j, keys in enumerate(steps):
        rows = [table[k] for k in keys]
        cost = t.batchcost(rows)
        mass = sum(sum(masks[k]) for k in keys)
        assert mass > 0
        lr = core.adjust(j, len(steps), LR)
        for grp in r.opt.param_groups:
            grp['lr'] = lr
        r.opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        seen = 0
        for batch in core.stepsizes(sorted(rows, key=lambda x: len(x[1]) + len(x[2])), tokens=3584):
            ids, target, ri, rj = core.pack(r.tok, batch)
            seen += ids.numel()
            w = [v for u, _, __ in batch for v in masks[u]]
            assert len(w) == target.numel()
            h = r.decoder(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
            logits = r.net.get_base_model().lm_head(h[ri, rj])
            ce = torch.nn.functional.cross_entropy(logits.float(), target, reduction='none')
            mult = torch.as_tensor(w, device=ce.device, dtype=ce.dtype)
            obj = (mult * ce).sum() / mass
            obj.backward()
            total_loss += float(obj.detach())
            del h, logits, ce, obj
        grad = float(torch.nn.utils.clip_grad_norm_(r.params, 1.0, error_if_nonfinite=True))
        assert math.isfinite(grad) and seen == cost['padded']
        r.opt.step()
        trace.append(dict(step=j, loss=total_loss, lr=lr, grad=grad, mass=float(mass), **cost))
    r.opt.zero_grad(set_to_none=True)
    r.net.eval()
    return trace


def run_train(m, variant, part):
    import torch
    from schoollm import loadweights, save
    assert variant in VARIANTS
    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    arms = subsets(m)[part]
    d = home(m, variant, part, j)
    d.mkdir(parents=True, exist_ok=False)
    sig = dict(m=m, variant=variant, part=part, cfg=VARIANTS[variant],
               files={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__)),
                      str(DOC.resolve().relative_to(ROOT)): sha(DOC)})
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a0 = p916.src.menus.config(m, '0', arms[0])
    r = t.actor(m, d, a0.seed, LR)
    tr = panel.FixedSize(r.tok)
    table, masks, steps = build_archive_lessons(tr, variant)
    all_msgs, r834, r878, p878 = eval_prompts()
    tr.check()

    states = {arm: p916.src.adapter(m, 'A', arm) for arm in arms}
    outputs = {}
    traces = {}
    new_adapters = {}
    for arm in arms:
        obj = states[arm]
        p = ROOT / obj['file']
        assert sha(p) == obj['adapter']
        r.reset()
        loadweights(r, p)
        traces[arm] = train_variant(r, table, masks, steps)
        new_adapters[arm] = save(r, d / f'{arm}.safetensors')
        assert new_adapters[arm] != obj['adapter']
        out = gen.greedy(r, all_msgs, cap=CAP, budget=32768)
        outputs[arm] = out
        print('cal918', m, variant, part, arm, 'loss_end:', round(traces[arm][-1]['loss'], 4),
              'n_eval:', len(out), round(time.monotonic() - timer, 1), flush=True)

    out_sha = put(d / 'outputs.json', outputs)
    tr_sha = put(d / 'traces.json', traces)
    print('sealed', put(d / 'sealed.json', dict(
        m=m, variant=variant, part=part, job=j, sig=sig, code=code,
        env=sha(d / 'environment.json'), refs=states, adapters=new_adapters,
        out_sha=out_sha, trace_sha=tr_sha, n_msgs=len(all_msgs), proof878=p878,
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated(),
    )), flush=True)


def run_verify(m, variant, part, j):
    timer = time.monotonic()
    arms = subsets(m)[part]
    d = home(m, variant, part, j)
    z = load(d / 'sealed.json')
    assert (z['m'], z['variant'], z['part'], z['job']) == (m, variant, part, j)
    assert z['out_sha'] == sha(d / 'outputs.json') and z['trace_sha'] == sha(d / 'traces.json')
    assert z['code'] == sha(d / 'source.tar.gz') and z['env'] == sha(d / 'environment.json')
    tr = panel.FixedSize(t.tokenizer(m))
    all_msgs, r834, r878, p878 = eval_prompts()
    assert z['proof878'] == p878 and z['n_msgs'] == len(all_msgs)
    raw_out = load(d / 'outputs.json')
    decoded = {}
    for arm in arms:
        assert p916.src.adapter(m, 'A', arm) == z['refs'][arm]
        assert sha(d / f'{arm}.safetensors') == z['adapters'][arm]
        arm_raw = raw_out[arm]
        assert set(arm_raw) == set(all_msgs)
        props = {}
        for h, msg in all_msgs.items():
            x = arm_raw[h]
            ans = gen.check(tr, msg, x, CAP)
            stop = (x['seq'][-1] == tr.eos_token_id)
            interior = x['seq'][:-1] if stop else x['seq']
            plain = tr.decode(interior, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            props[h] = dict(text=plain, inputs=x['tokens'], outputs=len(x['seq']),
                            digest=x['digest'], stopped=stop, special=(plain != ans))
        decoded[arm] = props
    tr.check()
    out_d = dest(m, variant, part)
    out_d.mkdir(parents=True, exist_ok=False)
    calls_sha = put(out_d / 'calls.json', decoded)
    print('verified', put(out_d / 'checked.json', dict(
        job=j, verifier=os.environ['SLURM_JOB_ID'], sealed=sha(d / 'sealed.json'),
        calls=calls_sha, elapsed=time.monotonic() - timer,
    )), flush=True)


def score_all(m):
    """Score all 4 weight-space variants against raw baseline on both 834 (800 req) and 878 (460 req) with paired bootstrap CIs."""
    tic = time.monotonic()
    syntax.test()
    _, r834, r878, _ = eval_prompts()
    truth834_map = syntax.tape()
    keys834 = sorted(truth834_map)
    truth834 = [truth834_map[k] for k in keys834]
    tasks878 = st_src.source.questions('end')
    truth878_map = {x['key']: x for x in load(st_src.source.OUT / 'end_truth.json')}
    keys878 = [x['key'] for x in tasks878]
    truth878 = [truth878_map[k] for k in keys878]
    seen_calls = {p916.src.menus.src.basic.call(x) for x in p916.src.menus.src.old.state(3)[1]}
    assigns = {arm: p916.src.menus.design.assignments(arm) for arm in ARMS if arm != 'B'}

    # Load verified decoded calls for all variants
    calls_by_var = {}
    receipts = {}
    for var in VARIANTS:
        cdict = {}
        rdict = {}
        for part in subsets(m):
            f = dest(m, var, part) / 'checked.json'
            if not f.is_file():
                continue
            chk = load(f)
            assert chk['verifier'] != chk['job']
            c = load(dest(m, var, part) / 'calls.json')
            assert sha(dest(m, var, part) / 'calls.json') == chk['calls']
            cdict.update(c)
            rdict[part] = sha(f)
        if set(cdict) == set(ARMS):
            calls_by_var[var] = cdict
            receipts[var] = rdict
    assert calls_by_var, 'No completed variants found!'

    rows_out = []
    for split_name, keys, truth, routes in [
        ('ste834', keys834, truth834, r834),
        ('ste878', keys878, truth878, r878),
    ]:
        novel_mask = np.array([(p916.src.menus.src.basic.call(g) not in seen_calls) and bool(g['args']) for g in truth], dtype=bool)
        x1_asgn = assigns['X1']
        pair_buckets = collections.defaultdict(lambda: collections.defaultdict(list))
        for i, g in enumerate(truth):
            nm = hx(g['action'])
            h = x1_asgn.get(nm)
            if h:
                pair_buckets[(h['stage'], h['pair'])][nm].append(i)
        complete_pairs = sorted(k for k, d in pair_buckets.items() if len(d) == 2)
        if len(complete_pairs) == 18:
            boot = paired832.boot(complete_pairs)
        else:
            rng_p = np.random.default_rng(11729)
            boot = np.zeros((10000, len(complete_pairs)))
            for stg in sorted({v[0] for v in complete_pairs}):
                ids = [j for j, v in enumerate(complete_pairs) if v[0] == stg]
                boot[:, ids] = rng_p.multinomial(len(ids), [1 / len(ids)] * len(ids), 10000) / len(complete_pairs)
        api_buckets = collections.defaultdict(list)
        for i, g in enumerate(truth):
            api_buckets[(g['at'], hx(g['action']))].append(i)
        all_apis = sorted(api_buckets)
        rng_a = np.random.default_rng(50918)
        boot_all = np.zeros((10000, len(all_apis)))
        for stg in sorted({k[0] for k in all_apis}):
            cols = [j for j, k in enumerate(all_apis) if k[0] == stg]
            boot_all[:, cols] = rng_a.multinomial(len(cols), [1 / len(cols)] * len(cols), size=10000)
        boot_all /= len(all_apis)

        for var, cdict in calls_by_var.items():
            # [joint, method, arguments, copies]
            arr = np.zeros((7, len(keys), 4, 4), dtype=np.float64)
            for fi, arm in enumerate(ARMS):
                props = cdict[arm]
                for i, (k, g) in enumerate(zip(keys, truth, strict=True)):
                    for vi, vw in enumerate(VIEWS):
                        p = props[routes[k][vw]]
                        _, mk = syntax.check(p, g)
                        arr[fi, i, vi] = [mk['joint'], mk['method'], mk['arguments'], int(p['text'].strip() in seen_calls)]
            for sub_name, mask in (('all', None), ('novel', novel_mask)):
                p_rows = []
                for pk in complete_pairs:
                    api_vecs = []
                    for nm, idxs in sorted(pair_buckets[pk].items()):
                        sub = [i for i in idxs if mask is None or mask[i]]
                        if not sub:
                            continue
                        rv = np.zeros((3, 2, 4, 4), dtype=np.float64)
                        for ri, rep in enumerate('123'):
                            fx = ARMS.index('X' + rep)
                            fy = ARMS.index('Y' + rep)
                            sx = assigns['X' + rep][nm]['sign']
                            c_fi, s_fi = (fx, fy) if sx == 1 else (fy, fx)
                            rv[ri, 0] = arr[c_fi, sub].mean(axis=0)
                            rv[ri, 1] = arr[s_fi, sub].mean(axis=0)
                        api_vecs.append(rv.mean(axis=0))
                    if len(api_vecs) == 2:
                        p_rows.append(np.mean(api_vecs, axis=0))
                p_arr = np.asarray(p_rows)
                u, v = p_arr[:, 0], p_arr[:, 1]
                fam = (u[:, 0] + u[:, 3] + v[:, 1] + v[:, 2]) / 4.0
                conf = (v[:, 0] + v[:, 3] + u[:, 1] + u[:, 2]) / 4.0
                gap = fam - conf
                dD = u[:, 0] - v[:, 0]
                xy_api = np.asarray([arr[:6, [i for i in api_buckets[ak] if mask is None or mask[i]]].mean(axis=(0, 1))
                                     for ak in all_apis if any(mask is None or mask[i] for i in api_buckets[ak])])
                b_api = np.asarray([arr[6, [i for i in api_buckets[ak] if mask is None or mask[i]]].mean(axis=0)
                                    for ak in all_apis if any(mask is None or mask[i] for i in api_buckets[ak])])
                for mi, mname in enumerate(('joint', 'method', 'arguments', 'copies')):
                    g_mu = float(gap[:, mi].mean())
                    if sub_name == 'all':
                        glo, ghi = np.quantile(boot @ gap[:, mi], [0.025, 0.975])
                    else:
                        glo, ghi = float('nan'), float('nan')
                    rows_out.append(dict(
                        split=split_name, subset=sub_name, variant=var, metric=mname,
                        fam=float(fam[:, mi].mean()), conf=float(conf[:, mi].mean()),
                        gap=g_mu, gap_lo=float(glo), gap_hi=float(ghi),
                        delta_D=float(dD[:, mi].mean()),
                        xy_all=float(xy_api[:, :, mi].mean()), xy_D=float(xy_api[:, 0, mi].mean()), xy_L=float(xy_api[:, 3, mi].mean()),
                        b_all=float(b_api[:, :, mi].mean()), b_D=float(b_api[:, 0, mi].mean()), b_L=float(b_api[:, 3, mi].mean()),
                    ))

    sdir = score_dest(m)
    sdir.mkdir(parents=True, exist_ok=True)
    sum_sha = eval835.write(sdir / 'summary.csv', rows_out)
    cert = put(sdir / 'checked.json', dict(
        model=m, job=os.environ.get('SLURM_JOB_ID', 'local'),
        receipts=receipts, summary=sum_sha, code=sha(Path(__file__)), elapsed=time.monotonic() - tic,
    ))
    print('=== CERTIFIED STUDY 918 WEIGHT-SPACE CALIBRATION SUMMARY ===', cert, flush=True)
    for sp in ('ste834', 'ste878'):
        print(f'\n--- {sp} (joint) ---')
        print(f"{'Sub':<6} {'Variant':<15} {'Fam':>6} {'Conf':>6} {'Gap':>7} {'Gap_D':>7} {'XY_all':>6} {'XY_D':>6} {'XY_L':>6} {'B_all':>6} {'B_D':>6}")
        for r in rows_out:
            if r['split'] == sp and r['metric'] == 'joint':
                print(f"{r['subset']:<6} {r['variant']:<15} {r['fam']*100:6.2f} {r['conf']*100:6.2f} {r['gap']*100:+7.2f} "
                      f"{r['delta_D']*100:+7.2f} {r['xy_all']*100:6.2f} {r['xy_D']*100:6.2f} {r['xy_L']*100:6.2f} "
                      f"{r['b_all']*100:6.2f} {r['b_D']*100:6.2f}")


def preflight():
    tr = panel.FixedSize(t.tokenizer('olmo7'))
    for var in VARIANTS:
        table, masks, steps = build_archive_lessons(tr, var)
        nz = sum(sum(m) for m in masks.values())
        tot = sum(len(m) for m in masks.values())
        print('pre918_ok', var, 'steps=', len(steps), 'masked_tokens=', int(nz), '/', tot, flush=True)
    all_msgs, r834, r878, p878 = eval_prompts()
    tr.check()
    print('ALL 918 PREFLIGHT PASSED n_msgs=', len(all_msgs), 'proof878=', p878[:12], flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    cmd = sys.argv[1]
    {'preflight': preflight, 'train': run_train, 'verify': run_verify, 'score': score_all}[cmd](*sys.argv[2:])
