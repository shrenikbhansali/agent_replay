"""Study 917: ALFWorld 859 6-procedure prior-vs-discrimination decomposition, archive PMD, prefix-grammar decode, and live simulator recovery."""
import sqlite3, os, sys, collections, itertools, math, time, json
import numpy as np
import cross855 as design
import round856 as copies
import enact857 as paths857
import rate858 as grade858
import stats859 as stats859
import trie730 as trie
import syntax605 as syn605
import behave666 as game666
import calibrate916 as cal916
from cross855 import ROOT, Path, hx, sha, put, load, t, panel, lib, ref, prev, fit, gen, cur, choose, FORMS, CAP, original, data

DOC = ROOT / 'notes/917_pre.md'
OUT = ROOT / 'results/program/917'
ARMS917 = ('B', 'X', 'Y')
VIEWS917 = ('FD', 'FR', 'LD', 'LR')  # (form, view)
NEUTRAL = ('N/A', '', '[MASK]')
METHODS917 = ('raw', 'raw_routine', 'blank', 'arch_prior', 'arch_off', 'arch_ce', 'batch_prior', 'oracle_routine')


def probe_home(tag, s, arm, j):
    return ROOT / 'runs' / f'alf917_probe_{tag}_{s}_{arm}_{j}'


def probe_dest(tag, s, arm):
    return OUT / 'probe' / tag / s / arm


def plan_dest(tag, s):
    return OUT / 'plan' / tag / s


def decode_home(tag, s, j):
    return ROOT / 'runs' / f'alf917_decode_{tag}_{s}_{j}'


def decode_dest(tag, s):
    return OUT / 'decode' / tag / s


def sim_dest(tag, s):
    return OUT / 'sim' / tag / s


def safe_rank(x, archive):
    valid_pool = [z for z in archive if original.valid(x, [z])]
    try:
        r = choose.rank(x, valid_pool, 'L')
        if len(r) == 3:
            return r
    except Exception:
        pass
    return sorted(valid_pool, key=lambda z: z['key'])[:3]


def release_prompts(tok, tag, s, i):
    """Build test (84*(i+1) x 4), archive (len(mem) x 4), and blank (3 x 4) prompts + routine trie tails."""
    bank, mem, _ = fit.state(s, i)
    routines = sorted(bank)
    assert len(routines) == i + 1
    tails = tok(routines, add_special_tokens=False).input_ids
    nl = tok.encode('\n', add_special_tokens=False)
    assert len(nl) == 1
    for r, tl in zip(routines, tails, strict=True):
        assert tok.decode(tl, clean_up_tokenization_spaces=False) == r
    # Test episodes
    users = ref.entries(s, i)
    assert len(users) == 84 * (i + 1)
    test_msgs_by_form = {}
    test_routes_by_form = {}
    for f in FORMS:
        msgs, routes, b2, _ = design.episodes(tag, s, i, f)
        assert b2 == bank
        test_msgs_by_form[f] = msgs
        test_routes_by_form[f] = routes
    test_cases = [x['case'] for x in users]
    test_msgs = []
    for u in test_cases:
        for f, w in VIEWS917:
            test_msgs.append(test_msgs_by_form[f][test_routes_by_form[f][u][w]])
    # Archive prompts (self-excluded from retrieval)
    # Attach room places metadata for each archive record
    _, desc = lib.audit.enrolled()
    mem_sorted = sorted(mem, key=lambda z: z['key'])
    arch_labels = [routines.index(z['call'].split(' | ')[0]) for z in mem_sorted]
    arch_msgs = []
    for z in mem_sorted:
        places = z.get('places')
        if places is None:
            # Look up from released records or scene obs
            places = data.scene(z['obs']) if 'obs' in z else []
        xz = dict(z, places=places)
        near_z = safe_rank(xz, mem)
        for f, w in VIEWS917:
            arch_msgs.append(design.message(tag, xz, bank, near_z if w == 'R' else [], f))
    # Blank neutral prompts (use first test episode's places list for valid scene header)
    first_places = data.scene(users[0]['obs'])
    blank_msgs = []
    for q in NEUTRAL:
        xb = dict(key='blank_' + q, q=q, places=first_places)
        near_b = safe_rank(xb, mem)
        for f, w in VIEWS917:
            blank_msgs.append(design.message(tag, xb, bank, near_b if w == 'R' else [], f))
    all_msgs = test_msgs + arch_msgs + blank_msgs
    seq = tok([gen.chat(tok, q) for q in all_msgs], add_special_tokens=False).input_ids
    assert max(map(len, seq)) + sum(map(len, tails)) < 3980
    groups = list(trie.groups(seq, tails))
    meta = dict(
        release=i, routines=routines, tails=hx(tails), lengths=[len(x) for x in tails],
        edges=nl, n_test=len(test_cases), n_arch=len(mem_sorted), n_blank=len(NEUTRAL),
        test_cases=test_cases, arch_labels=arch_labels,
        arch_counts={str(k): v for k, v in collections.Counter(arch_labels).items()},
        inputs=hx(seq), groups=hx(groups), fee=trie.costs(seq, tails, groups),
    )
    return seq, tails, groups, meta, bank, test_msgs


def adapter_ref(tag, s, arm, i):
    a = design.config(tag, s, arm)
    chk_file = copies.dest(a) / 'checked.json'
    chk = load(chk_file)
    d, z = copies.origin(a, chk['job'])
    p = copies.weight(d, i)
    assert sha(p) == z['adapters'][str(i)] and sha(d / 'sealed.json') == chk['digest']
    return dict(tag=tag, order=s, arm=arm, release=i, file=str(p.relative_to(ROOT)),
                adapter=z['adapters'][str(i)], proof=sha(chk_file), seed=a.seed)


def preflight():
    for tag in ('A7', 'A1'):
        m = 'olmo' + tag[1]
        tr = panel.FixedSize(t.tokenizer(m))
        for s in ('1', '2', '3'):
            for i in range(1, 6):
                seq, tails, groups, meta, bank, _ = release_prompts(tr, tag, s, i)
                for arm in ARMS917:
                    _ = adapter_ref(tag, s, arm, i)
            print('preflight_917_ok', tag, s, 'i=5:', meta['n_test'], meta['n_arch'], meta['arch_counts'], meta['fee']['calls'], flush=True)
        tr.check()
    print('ALL 917 PREFLIGHT PASSED', flush=True)


def run_probe(tag, s, arm):
    import torch
    from schoollm import loadweights
    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    arms = list(ARMS917) if arm == 'all' else [arm]
    m = 'olmo' + tag[1]
    d = probe_home(tag, s, arm, j)
    d.mkdir(parents=True, exist_ok=False)
    sig = dict(tag=tag, order=s, arm=arm, files={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__)),
                                                 str(DOC.resolve().relative_to(ROOT)): sha(DOC)})
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a0 = design.config(tag, s, arms[0])
    r = t.actor(m, d, a0.seed, a0.lr)
    tr = panel.FixedSize(r.tok)

    arrays = {}
    metas = {}
    refs = {}
    checks = {}
    stats = {}
    for v in arms:
        for i in range(1, 6):
            seq, tails, groups, meta, bank, _ = release_prompts(tr, tag, s, i)
            metas[f'{i}'] = meta
            obj = adapter_ref(tag, s, v, i)
            refs[f'{v}_{i}'] = obj
            p = ROOT / obj['file']
            assert sha(p) == obj['adapter']
            loadweights(r, p)
            r.net.eval()
            with torch.inference_mode():
                layout = trie.program(tails, meta['edges'])
                checks[f'{v}_{i}'] = trie.test(r, seq, tails, meta, layout)
                scores = torch.full((len(seq), len(tails)), float('nan'), device='cuda', dtype=torch.float32)
                for gi, b in enumerate(groups):
                    scores[b] = trie.compute(r, [seq[k] for k in b], layout, not gi)
                z = scores.cpu().numpy()
            assert np.isfinite(z).all() and z.max() < 1e-5
            mass = np.exp(z.astype(np.float64)).sum(-1)
            assert np.all(mass <= 1.0001) and np.all(mass > 0)
            nt = meta['n_test'] * 4
            na = meta['n_arch'] * 4
            arrays[f'{v}_{i}_test'] = z[:nt].reshape(meta['n_test'], 4, len(tails))
            arrays[f'{v}_{i}_arch'] = z[nt:nt + na].reshape(meta['n_arch'], 4, len(tails))
            arrays[f'{v}_{i}_blank'] = z[nt + na:].reshape(meta['n_blank'], 4, len(tails))
            stats[f'{v}_{i}'] = dict(min=float(mass.min()), mean=float(mass.mean()), max=float(mass.max()), excess=int((mass > 1).sum()))
            print('probe917', tag, s, v, i, stats[f'{v}_{i}'], round(time.monotonic() - timer, 2), flush=True)
    tr.check()
    np.savez(d / 'logp.npz', **arrays)
    print('sealed', put(d / 'sealed.json', dict(
        tag=tag, order=s, arm=arm, job=j, sig=sig, code=code, env=sha(d / 'environment.json'),
        metas=metas, refs=refs, checks=checks, stats=stats, raw_sha=sha(d / 'logp.npz'),
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated(),
    )), flush=True)


def verify_probe(tag, s, arm, j):
    arms = list(ARMS917) if arm == 'all' else [arm]
    m = 'olmo' + tag[1]
    d = probe_home(tag, s, arm, j)
    z = load(d / 'sealed.json')
    assert (z['tag'], z['order'], z['arm'], z['job']) == (tag, s, arm, j)
    assert z['raw_sha'] == sha(d / 'logp.npz') and z['code'] == sha(d / 'source.tar.gz') and z['env'] == sha(d / 'environment.json')
    npz = np.load(d / 'logp.npz')
    tr = panel.FixedSize(t.tokenizer(m))
    for i in range(1, 6):
        _, _, _, meta, _, _ = release_prompts(tr, tag, s, i)
        assert z['metas'][str(i)] == meta
        for v in arms:
            assert adapter_ref(tag, s, v, i) == z['refs'][f'{v}_{i}']
            for c, row in zip(('direct', 'reversed'), z['checks'][f'{v}_{i}'], strict=True):
                assert row['test'] == c and row['mean'] < 0.1 and row['maximum'] < 0.65
            t_arr = npz[f'{v}_{i}_test']
            a_arr = npz[f'{v}_{i}_arch']
            b_arr = npz[f'{v}_{i}_blank']
            assert t_arr.shape == (meta['n_test'], 4, i + 1) and a_arr.shape == (meta['n_arch'], 4, i + 1) and b_arr.shape == (3, 4, i + 1)
            cat = np.concatenate([t_arr.reshape(-1, i + 1), a_arr.reshape(-1, i + 1), b_arr.reshape(-1, i + 1)], axis=0)
            assert np.isfinite(cat).all() and cat.max() < 1e-5
            mass = np.exp(cat.astype(np.float64)).sum(-1)
            assert mass.min() > 0 and mass.max() <= 1.0001
            assert abs(float(mass.mean()) - z['stats'][f'{v}_{i}']['mean']) < 1e-9
    tr.check()
    dest = probe_dest(tag, s, arm)
    dest.mkdir(parents=True, exist_ok=False)
    print('verified', put(dest / 'checked.json', dict(
        job=j, verifier=os.environ['SLURM_JOB_ID'], sealed=sha(d / 'sealed.json'), raw_sha=z['raw_sha'],
    )), flush=True)


def load_probes(tag, s):
    """Load certified probe arrays for arms B, X, Y (either combined 'all' or split per-arm)."""
    if (probe_dest(tag, s, 'all') / 'checked.json').is_file():
        f = probe_dest(tag, s, 'all') / 'checked.json'
        c = load(f)
        d = probe_home(tag, s, 'all', c['job'])
        assert sha(d / 'logp.npz') == c['raw_sha'] and c['verifier'] != c['job']
        npz = np.load(d / 'logp.npz')
        return {k: npz[k].astype(np.float64) for k in npz.files}, {'all': sha(f)}
    out = {}
    keys = {}
    for arm in ARMS917:
        f = probe_dest(tag, s, arm) / 'checked.json'
        c = load(f)
        d = probe_home(tag, s, arm, c['job'])
        assert sha(d / 'logp.npz') == c['raw_sha'] and c['verifier'] != c['job']
        npz = np.load(d / 'logp.npz')
        for k in npz.files:
            out[k] = npz[k].astype(np.float64)
        keys[arm] = sha(f)
    return out, keys


def pairwise_discrim(L, y):
    """Prior-invariant pairwise routine discrimination accuracy & logistic loss across opposite-class pairs."""
    # For any pair of rows (i, j) with y_i != y_j, the 2x2 interaction
    # delta(i, j) = (L[i, y_i] - L[i, y_j]) + (L[j, y_j] - L[j, y_i])
    # is STRICTLY invariant to arbitrary row shifts a_i and arbitrary column/routine offsets v_r!
    n, k = L.shape
    acc_num, loss_sum, pairs = 0.0, 0.0, 0
    # Vectorized over all pairs (r1 < r2)
    by_r = [np.where(y == r)[0] for r in range(k)]
    for r1 in range(k):
        idx1 = by_r[r1]
        if len(idx1) == 0:
            continue
        for r2 in range(r1 + 1, k):
            idx2 = by_r[r2]
            if len(idx2) == 0:
                continue
            d1 = L[idx1, r1] - L[idx1, r2]  # (n1,)
            d2 = L[idx2, r2] - L[idx2, r1]  # (n2,)
            tot = d1[:, None] + d2[None, :]  # (n1, n2)
            acc_num += float(np.sum(tot > 0) + 0.5 * np.sum(tot == 0))
            loss_sum += float(np.sum(np.logaddexp(0.0, -tot)))
            pairs += int(tot.size)
    return (acc_num / pairs if pairs else float('nan')), (loss_sum / pairs if pairs else float('nan')), pairs


def build_plan(tag, s):
    """Analyze prior vs discrimination on ALFWorld, fit zero-label archive offsets, and build dedup decode plan."""
    tic = time.monotonic()
    probes, probe_keys = load_probes(tag, s)
    g857 = paths857.checked(paths857.config(tag, s, '12345'))
    _, desc = lib.audit.enrolled()
    arrived = {x['case']: j for j in range(6) for x in prev.public(s, j)[32:]}

    diag_rows = []
    energy_rows = []
    # pred_map[meth][arm][i] = int array (n_test, 4) of chosen routine indices
    preds = {meth: {arm: {} for arm in ARMS917} for meth in METHODS917 if meth != 'raw'}
    raw_routine_idx = {arm: {} for arm in ARMS917}
    tasks_to_decode = []  # list of (arm, i, vi, case_idx, routine_idx)
    audit_tasks = []

    for i in range(1, 6):
        bank, mem, _ = fit.state(s, i)
        routines = sorted(bank)
        r_to_idx = {r: idx for idx, r in enumerate(routines)}
        sem_to_idx = {lib.label(dict(code=r, obj='a', place='b'))[0]: idx for idx, r in enumerate(routines)}
        mem_sorted = sorted(mem, key=lambda z: z['key'])
        arch_labels = np.array([r_to_idx[z['call'].split(' | ')[0]] for z in mem_sorted], dtype=np.int64)
        users = ref.entries(s, i)
        test_cases = [x['case'] for x in users]
        y_true = np.array([sem_to_idx[lib.audit.triple(desc[u])[0]] for u in test_cases], dtype=np.int64)
        incoming = np.array([arrived[u] == i for u in test_cases], dtype=bool)
        # Check variance decomposition of X - Y log-scores across displays
        for vi, (f, w) in enumerate(VIEWS917):
            Lx = probes[f'X_{i}_test'][:, vi, :]
            Ly = probes[f'Y_{i}_test'][:, vi, :]
            D = Lx - Ly
            D = D - D.mean(axis=1, keepdims=True)
            tot_var = float(np.sum(D ** 2))
            col_mean = D.mean(axis=0, keepdims=True)
            col_var = float(np.sum(np.broadcast_to(col_mean, D.shape) ** 2))
            energy_rows.append(dict(tag=tag, order=s, release=i + 1, view=f + w, total_ss=tot_var,
                                    col_ss=col_var, col_share=(col_var / tot_var if tot_var > 0 else float('nan'))))

        for arm in ARMS917:
            # Certified raw routine predictions from enact857
            raw_r = np.empty((len(users), 4), dtype=np.int64)
            for vi, (f, w) in enumerate(VIEWS917):
                tr_map = g857['plans'][str(i)][arm + f + w]
                for ci, u in enumerate(test_cases):
                    code = tr_map[u]
                    form_obj = g857['slots'][code]['form']
                    raw_r[ci, vi] = sem_to_idx[lib.label(form_obj)[0]]
            raw_routine_idx[arm][i] = raw_r

            for meth in preds:
                preds[meth][arm][i] = np.empty((len(users), 4), dtype=np.int64)

            for vi, (f, w) in enumerate(VIEWS917):
                L_test = probes[f'{arm}_{i}_test'][:, vi, :]
                L_arch = probes[f'{arm}_{i}_arch'][:, vi, :]
                L_blank = probes[f'{arm}_{i}_blank'][:, vi, :]
                # Compute prior-invariant pairwise discrimination
                p_acc, p_loss, n_pairs = pairwise_discrim(L_test, y_true)
                # Also separately for incoming vs earlier? On incoming vs earlier, pairwise_discrim on all episodes
                # uses every (r1, r2) pair including incoming vs earlier!
                is_fam_in = None
                if arm in ('X', 'Y'):
                    # Incoming skill pairing sign matches stats859.diff:
                    # X: F+D or L+R (+1); Y: F+R or L+D (+1) for incoming; opposite for earlier
                    plus = ((f == 'F' and w == 'D') or (f == 'L' and w == 'R')) if arm == 'X' else ((f == 'F' and w == 'R') or (f == 'L' and w == 'D'))
                    is_fam_in = int(plus)
                diag_rows.append(dict(tag=tag, order=s, release=i + 1, arm=arm, view=f + w,
                                      fam_incoming=is_fam_in, pair_acc=p_acc, pair_loss=p_loss, n_pairs=n_pairs,
                                      raw_acc=float(np.mean(raw_r[:, vi] == y_true)),
                                      raw_in_acc=float(np.mean(raw_r[incoming, vi] == y_true[incoming])),
                                      raw_ea_acc=float(np.mean(raw_r[~incoming, vi] == y_true[~incoming]))))
                # Fit calibration offsets (using exact archive class counts when mem is slightly unbalanced across routines)
                u_blank = cal916.fit_blank(L_blank)
                k_cls = len(routines)
                arch_counts = np.bincount(arch_labels, minlength=k_cls).astype(np.float64)
                arch_freq = arch_counts / arch_counts.sum()
                u_ap, _ = cal916.fit_prior(L_arch, target=arch_freq)
                u_ce, _ = cal916.fit_ce(L_arch, arch_labels, lam=0.05)
                if i >= 2:  # >= 3 routines: balance non-target rows by exact inverse class frequency
                    # Replicate or target-adjust: expected non-target share for class r is (1 - arch_freq[r]) / (k_cls - 1)
                    # Equivalently solve fit_prior_masked on exact class-balanced rows (repeat LCM or target adjustment)
                    # Using exact target proportional to non-target availability (N - count[r]) / sum_j(N - count[j]):
                    nt_target = (len(arch_labels) - arch_counts)
                    nt_target = nt_target / nt_target.sum()
                    # Solve masked dual with nt_target
                    x_m = np.asarray(L_arch, dtype=np.float64)
                    n_m, c_m = x_m.shape
                    allowed = np.ones((n_m, c_m), dtype=bool)
                    allowed[np.arange(n_m), arch_labels] = False
                    t_m = nt_target * n_m
                    u_ao = np.zeros(c_m, dtype=np.float64)
                    eye_m = np.eye(c_m)
                    for _ in range(120):
                        z_m = np.where(allowed, x_m + u_ao[None, :], -np.inf)
                        mm = z_m.max(axis=1, keepdims=True)
                        em = np.where(allowed, np.exp(z_m - mm), 0.0)
                        pm = em / em.sum(axis=1, keepdims=True)
                        gm = pm.sum(axis=0) - t_m
                        if np.max(np.abs(gm)) / n_m < 1e-10:
                            break
                        Hm = np.diag(pm.sum(axis=0)) - pm.T @ pm + max(1e-12, 1e-8 * float(np.max(np.abs(gm)))) * eye_m
                        Am = np.zeros((c_m + 1, c_m + 1)); Am[:c_m, :c_m] = Hm; Am[:c_m, c_m] = 1.0; Am[c_m, :c_m] = 1.0
                        rhsm = np.zeros(c_m + 1); rhsm[:c_m] = -gm
                        dm = np.linalg.solve(Am, rhsm)[:c_m]; dm -= dm.mean()
                        fm = float(np.sum(mm[:, 0] + np.log(em.sum(axis=1))) - np.dot(t_m, u_ao))
                        sl = float(np.dot(gm, dm))
                        if sl >= 0: dm = -gm; dm -= dm.mean(); sl = float(np.dot(gm, dm))
                        st_sz = 1.0
                        while st_sz > 1e-12:
                            un = u_ao + st_sz * dm; un -= un.mean()
                            zn = np.where(allowed, x_m + un[None, :], -np.inf)
                            mn = zn.max(axis=1, keepdims=True)
                            en = np.where(allowed, np.exp(zn - mn), 0.0)
                            fn = float(np.sum(mn[:, 0] + np.log(en.sum(axis=1))) - np.dot(t_m, un))
                            if fn <= fm + 1e-4 * st_sz * sl:
                                u_ao = un; break
                            st_sz *= 0.5
                    u_ao -= u_ao.mean()
                else:
                    u_ao = u_ce.copy()
                u_bp, _ = cal916.fit_prior(L_test)
                preds['raw_routine'][arm][i][:, vi] = L_test.argmax(axis=1)
                preds['blank'][arm][i][:, vi] = (L_test + u_blank[None, :]).argmax(axis=1)
                preds['arch_prior'][arm][i][:, vi] = (L_test + u_ap[None, :]).argmax(axis=1)
                preds['arch_off'][arm][i][:, vi] = (L_test + u_ao[None, :]).argmax(axis=1)
                preds['arch_ce'][arm][i][:, vi] = (L_test + u_ce[None, :]).argmax(axis=1)
                preds['batch_prior'][arm][i][:, vi] = (L_test + u_bp[None, :]).argmax(axis=1)
                preds['oracle_routine'][arm][i][:, vi] = y_true

            # Deduplicate changed (arm, i, vi, ci, rid) pairs
            changed = set()
            reusable = []
            all_sel = set()
            for meth in preds:
                arr = preds[meth][arm][i]
                for ci in range(len(users)):
                    for vi in range(4):
                        all_sel.add((vi, ci, int(arr[ci, vi])))
            for vi, ci, rid in sorted(all_sel):
                if rid == int(raw_r[ci, vi]):
                    reusable.append((arm, i, vi, ci, rid))
                else:
                    changed.add((arm, i, vi, ci, rid))
            for item in sorted(changed):
                tasks_to_decode.append(list(item))
            if reusable:
                rng = np.random.default_rng(int(hx(['audit917', tag, s, arm, i])[:8], 16))
                take = sorted(rng.choice(len(reusable), size=min(10, len(reusable)), replace=False).tolist())
                for idx_r in take:
                    audit_tasks.append(list(reusable[idx_r]))
                    tasks_to_decode.append(list(reusable[idx_r]))

    pdir = plan_dest(tag, s)
    pdir.mkdir(parents=True, exist_ok=True)
    # Pack predictions into npz
    npz_dict = {}
    for meth in preds:
        for arm in ARMS917:
            for i in range(1, 6):
                npz_dict[f'{meth}_{arm}_{i}'] = preds[meth][arm][i]
    for arm in ARMS917:
        for i in range(1, 6):
            npz_dict[f'raw_{arm}_{i}'] = raw_routine_idx[arm][i]
    np.savez(pdir / 'preds.npz', **npz_dict)
    doc = dict(
        tag=tag, order=s, job=os.environ.get('SLURM_JOB_ID', 'local'),
        probes=probe_keys, enact=g857['stamp'],
        tasks=tasks_to_decode, audit=audit_tasks,
        n_tasks=len(tasks_to_decode), n_audit=len(audit_tasks),
        diagnostics=diag_rows, energy=energy_rows,
        preds_sha=sha(pdir / 'preds.npz'), code=sha(Path(__file__)),
        elapsed=time.monotonic() - tic,
    )
    h = put(pdir / 'plan.json', doc)
    print(f'PLAN 917 SEALED {tag}/{s}: tasks={len(tasks_to_decode)} audit={len(audit_tasks)} sha={h}', flush=True)
    # Print pre-simulation routine-accuracy summary!
    print('\n=== ALFWORLD ROUTINE ACCURACY & DISCRIMINATION SUMMARY ===')
    print(f"Additive col_share of (X-Y) variance: {np.mean([r['col_share'] for r in energy_rows])*100:.2f}%")
    print(f"Prior-invariant pairwise discrimination (B/X/Y mean): "
          f"acc={np.mean([r['pair_acc'] for r in diag_rows])*100:.3f}%, "
          f"loss={np.mean([r['pair_loss'] for r in diag_rows]):.4f}")
    for meth in ('raw', 'raw_routine', 'blank', 'arch_prior', 'arch_off', 'arch_ce', 'batch_prior'):
        fam_vals, conf_vals, b_vals = [], [], []
        for i in range(1, 6):
            bank, _, _ = fit.state(s, i)
            routines = sorted(bank)
            sem_to_idx = {lib.label(dict(code=r, obj='a', place='b'))[0]: idx for idx, r in enumerate(routines)}
            users = ref.entries(s, i)
            y_true = np.array([sem_to_idx[lib.audit.triple(desc[x['case']])[0]] for x in users], dtype=np.int64)
            incoming = np.array([arrived[x['case']] == i for x in users], dtype=bool)
            for arm in ARMS917:
                arr = raw_routine_idx[arm][i] if meth == 'raw' else preds[meth][arm][i]
                if arm == 'B':
                    b_vals.append(float(np.mean(arr == y_true[:, None])))
                    continue
                for vi, (f, w) in enumerate(VIEWS917):
                    plus = ((f == 'F' and w == 'D') or (f == 'L' and w == 'R')) if arm == 'X' else ((f == 'F' and w == 'R') or (f == 'L' and w == 'D'))
                    in_acc = float(np.mean(arr[incoming, vi] == y_true[incoming]))
                    ea_acc = float(np.mean(arr[~incoming, vi] == y_true[~incoming]))
                    (fam_vals if plus else conf_vals).append(in_acc)
                    (conf_vals if plus else fam_vals).append(ea_acc)
        fm, cm, bm = np.mean(fam_vals) * 100, np.mean(conf_vals) * 100, np.mean(b_vals) * 100
        print(f"{meth:<14} fam={fm:6.2f}% conf={cm:6.2f}% gap={fm-cm:+6.2f}pp fixed={(fm+cm)/2:6.2f}% B={bm:6.2f}%")


def build_arg_grammar(tr):
    """Grammar for `<object>\\n<destination><eos>` (independent of routine prefix!)."""
    eos = tr.eos_token_id
    all_obj = sorted(lib.vocabulary())
    nl = tr.encode('\n', add_special_tokens=False)
    assert len(nl) == 1
    enc = dict(zip(all_obj, tr(all_obj, add_special_tokens=False).input_ids, strict=True))
    links = collections.defaultdict(set)
    for o, d in itertools.product(all_obj, all_obj):
        seq = tuple(enc[o] + nl + enc[d]) + (eos,)
        for i, tok_id in enumerate(seq):
            links[seq[:i]].add(tok_id)
    return {k: tuple(sorted(v)) for k, v in links.items()}


def run_decode(tag, s):
    """GPU prefix-conditioned grammar-constrained decoding for all changed ALFWorld (arm, i, vi, ci, rid) pairs."""
    import torch
    from transformers import LogitsProcessorList
    from schoollm import loadweights

    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    m = 'olmo' + tag[1]
    pfile = plan_dest(tag, s) / 'plan.json'
    pdoc = load(pfile)
    d = decode_home(tag, s, j)
    d.mkdir(parents=True, exist_ok=False)
    sig = dict(tag=tag, order=s, plan=sha(pfile), files={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__))})
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a0 = design.config(tag, s, 'B')
    r = t.actor(m, d, a0.seed, a0.lr)
    tr = panel.FixedSize(r.tok)
    arg_grammar = build_arg_grammar(tr)
    nl = tr.encode('\n', add_special_tokens=False)
    eos = tr.eos_token_id
    pad = tr.pad_token_id

    # Group tasks by (arm, i) so each adapter is loaded once
    by_ai = collections.defaultdict(list)
    for item in pdoc['tasks']:
        arm, i, vi, ci, rid = item
        by_ai[(arm, i)].append((vi, ci, rid))

    # Pre-load prompt strings per release
    prompts_by_i = {}
    routines_by_i = {}
    banks_by_i = {}
    tails_by_i = {}
    for i in range(1, 6):
        bank, _, _ = fit.state(s, i)
        routines = sorted(bank)
        routines_by_i[i] = routines
        banks_by_i[i] = bank
        tails_by_i[i] = tr(routines, add_special_tokens=False).input_ids
        users = ref.entries(s, i)
        test_cases = [x['case'] for x in users]
        msg_grid = {}
        for f in FORMS:
            msgs, routes, _, _ = design.episodes(tag, s, i, f)
            msg_grid[f] = (msgs, routes)
        prompts_by_i[i] = [[gen.prepare(tr, msg_grid[f][0][msg_grid[f][1][u][w]]) for f, w in VIEWS917] for u in test_cases]

    outputs = {}
    refs = {}
    for (arm, i), items in sorted(by_ai.items()):
        obj = adapter_ref(tag, s, arm, i)
        refs[f'{arm}_{i}'] = obj
        p = ROOT / obj['file']
        assert sha(p) == obj['adapter']
        loadweights(r, p)
        r.net.eval()
        net = r.net.get_base_model()
        encoded = {}
        for idx_t, (vi, ci, rid) in enumerate(items):
            pref = prompts_by_i[i][ci][vi] + tails_by_i[i][rid] + nl
            encoded[idx_t] = pref
        with torch.inference_mode():
            for pack in gen.groups(encoded, CAP, 22528):
                width = len(encoded[pack[-1]])
                x = [[pad] * (width - len(encoded[k])) + encoded[k] for k in pack]
                att = [[0] * (width - len(encoded[k])) + [1] * len(encoded[k]) for k in pack]
                lp = LogitsProcessorList([syn605.Force(arg_grammar, width, eos, pad)])
                y = net.generate(
                    input_ids=torch.tensor(x, device='cuda'),
                    attention_mask=torch.tensor(att, device='cuda'),
                    logits_processor=lp,
                    use_cache=True, do_sample=False, num_beams=1,
                    max_new_tokens=CAP, eos_token_id=eos, pad_token_id=pad,
                    return_dict_in_generate=False,
                )
                for k, g in zip(pack, y[:, width:].cpu().tolist(), strict=True):
                    seq = g[:g.index(eos) + 1]
                    vi, ci, rid = items[k]
                    full_seq = tails_by_i[i][rid] + nl + seq
                    plain = tr.decode(full_seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    bank = banks_by_i[i]
                    call = design.base.interpret(plain, bank, 'F')
                    key_str = f'{arm}:{i}:{vi}:{ci}:{rid}'
                    outputs[key_str] = dict(text=call, seq=full_seq)
        print('decode917', tag, s, arm, i, len(items), round(time.monotonic() - timer, 2), flush=True)
    tr.check()
    out_sha = put(d / 'outputs.json', outputs)
    print('sealed', put(d / 'sealed.json', dict(
        tag=tag, order=s, job=j, sig=sig, code=code, env=sha(d / 'environment.json'),
        refs=refs, n=len(outputs), out_sha=out_sha,
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated(),
    )), flush=True)


def run_simulate_and_score(tag, s, decode_job):
    """Verify decoded plans, execute ONLY new distinct (release, case, plan) in live ALFWorld simulator + sim.verify, and score with room-cluster bootstrap."""
    tic = time.monotonic()
    pfile = plan_dest(tag, s) / 'plan.json'
    pdoc = load(pfile)
    npz = np.load(plan_dest(tag, s) / 'preds.npz')
    d_dec = decode_home(tag, s, decode_job)
    z_dec = load(d_dec / 'sealed.json')
    assert z_dec['sig']['plan'] == sha(pfile) and z_dec['out_sha'] == sha(d_dec / 'outputs.json')
    dec_out = load(d_dec / 'outputs.json')
    assert len(dec_out) == pdoc['n_tasks']

    g857 = paths857.checked(paths857.config(tag, s, '12345'))
    _, desc = lib.audit.enrolled()
    arrived = {x['case']: j for j in range(6) for x in prev.public(s, j)[32:]}

    # Determinism audit on unchanged pairs
    exact_plan = 0
    for arm, i, vi, ci, rid in pdoc['audit']:
        ks = f'{arm}:{i}:{vi}:{ci}:{rid}'
        f, w = VIEWS917[vi]
        u = ref.entries(s, i)[ci]['case']
        old_code = g857['plans'][str(i)][arm + f + w][u]
        old_text = lib.emit(g857['slots'][old_code]['form'])
        if dec_out[ks]['text'] == old_text:
            exact_plan += 1
    print(f'audit917 determinism {tag}/{s}: {exact_plan}/{len(pdoc["audit"])} exact plans', flush=True)
    if pdoc['audit']:
        assert exact_plan >= int(0.95 * len(pdoc['audit']))

    # Collect all distinct (i, case, form) plans needed across all methods & check cache in g857['outcomes']
    cached_outcomes = g857['outcomes']
    needed_by_i = {str(i): {} for i in range(1, 6)}
    all_slots = dict(g857['slots'])
    # Map (arm, i, vi, ci, rid) -> plan code
    code_map = {}
    for ks, rec in dec_out.items():
        arm, i_s, vi_s, ci_s, rid_s = ks.split(':')
        i = int(i_s)
        ci = int(ci_s)
        bank, _, _ = fit.state(s, i)
        u = ref.entries(s, i)[ci]['case']
        form_obj = lib.decode(rec['text'], bank)
        assert form_obj and lib.emit(form_obj) == rec['text']
        code = hx([str(i), u, form_obj])
        job = dict(case=u, form=form_obj)
        assert all_slots.setdefault(code, job) == job
        if code not in cached_outcomes:
            needed_by_i[str(i)][code] = job
        code_map[ks] = code

    total_new = sum(len(v) for v in needed_by_i.values())
    print(f'sim917 {tag}/{s}: {total_new} new unique trajectories to execute live in ALFWorld simulator', flush=True)

    # Execute & independently verify new trajectories in live ALFWorld simulator
    new_outcomes = {}
    if total_new > 0:
        qs = ref.entries(s, 5)
        questions = {x['case']: x for x in qs}
        raw_keys = cur.release('keys')
        where = {k: raw_keys[k] for k in questions}
        keys_list = list(where.values())
        actors = {str(i): lib.remember(sum([fit.released(s, j) for j in range(i + 1)], [])) for i in range(1, 6)}
        with game666.play.games(keys_list, qs) as env:
            for k, jobs in needed_by_i.items():
                if not jobs:
                    continue
                locator = lib.Locator('memory', actors[k])
                for offset, block in game666.lang.core.slices(list(jobs), 'home'):
                    bkeys = [where[jobs[x]['case']] for x in block]
                    init = env.start(bkeys)
                    forms = [jobs[x]['form'] for x in block]
                    rows = lib.execute(env, bkeys, init, forms, locator)
                    env.finish()
                    # Independent replay verification in simulator!
                    init2 = env.start(bkeys)
                    rows2 = game666.sim.verify(env, bkeys, init2, forms, locator, rows)
                    env.finish()
                    assert rows == rows2
                    for x, row in zip(block, rows, strict=True):
                        new_outcomes[x] = row
                print(f'sim917 release {k} executed & verified: {len(jobs)} games ({round(time.monotonic()-tic, 1)}s)', flush=True)

    outcomes = {**cached_outcomes, **new_outcomes}

    # Score every method across all 1,680 episodes x 3 arms x 4 displays with room-cluster 10,000-draw bootstrap
    # Exact same aggregation as stats859.py: equal average over incoming & earlier, averaged over 5 releases!
    rooms_all = sorted({desc[x['case']]['room'] for x in ref.entries(s, 5)})
    assert len(rooms_all) == 55
    room_to_id = {r: idx for idx, r in enumerate(rooms_all)}
    rng = np.random.default_rng(70917)
    boot_w = rng.multinomial(55, [1.0 / 55] * 55, size=10000).astype(np.float64)  # (10000, 55)

    metrics_list = ('win', 'routine', 'item', 'place', 'joint', 'at15', 'steps')
    summary_rows = []
    for meth in METHODS917:
        # Collect per-episode metrics aggregated by (release, is_incoming, room_id) -> weighted average per release
        # Store per-release (fam, conf, B) arrays of shape (n_ep, 7) with room_id
        # Actually exact stats859 weights: average across releases 1..5 of equal(incoming, earlier),
        # where each (release, group) is weighted by room-cluster bootstrap weights!
        rel_fam = {r: np.zeros((10001, len(metrics_list))) for r in range(1, 6)}
        rel_conf = {r: np.zeros((10001, len(metrics_list))) for r in range(1, 6)}
        rel_B = {r: np.zeros((10001, len(metrics_list))) for r in range(1, 6)}
        for i in range(1, 6):
            bank, _, _ = fit.state(s, i)
            users = ref.entries(s, i)
            rids = np.array([room_to_id[desc[x['case']]['room']] for x in users], dtype=np.int64)
            incoming = np.array([arrived[x['case']] == i for x in users], dtype=bool)
            # Build weight matrix W_in, W_ea of shape (10001, n_ep)
            def make_w(mask):
                w = np.ones((10001, len(users)), dtype=np.float64)
                w[1:] = boot_w[:, rids]
                w[:, ~mask] = 0.0
                return w / w.sum(axis=1, keepdims=True)
            W_in = make_w(incoming)
            W_ea = make_w(~incoming)
            # Compute (3 arms, n_ep, 4 views, 7 metrics)
            cube = np.zeros((3, len(users), 4, len(metrics_list)), dtype=np.float64)
            for ai, arm in enumerate(ARMS917):
                arr = npz[f'{meth}_{arm}_{i}']
                for ci, x in enumerate(users):
                    u = x['case']
                    target = lib.audit.triple(desc[u])
                    for vi, (f, w) in enumerate(VIEWS917):
                        rid = int(arr[ci, vi])
                        ks = f'{arm}:{i}:{vi}:{ci}:{rid}'
                        if meth == 'raw' or ks not in code_map:
                            code = g857['plans'][str(i)][arm + f + w][u]
                        else:
                            code = code_map[ks]
                        form_obj = all_slots[code]['form']
                        game = outcomes[code]
                        op, o, l = [int(a == b) for a, b in zip(target, lib.label(form_obj), strict=True)]
                        yes = int(game['win'])
                        steps = float(game['steps'])
                        cube[ai, ci, vi] = [yes, op, o, l, op * o * l, int(yes and steps <= 15), steps]
            # B average over 4 views, incoming & earlier equal
            b_mean = cube[0].mean(axis=1)  # (n_ep, 7)
            rel_B[i] = 0.5 * (W_in @ b_mean) + 0.5 * (W_ea @ b_mean)
            # X (idx 1) and Y (idx 2): familiar for incoming = (X: FD, LR; Y: FR, LD)
            # Views order: 0=FD, 1=FR, 2=LD, 3=LR
            plus = 0.25 * (cube[1, :, 0] + cube[1, :, 3] + cube[2, :, 1] + cube[2, :, 2])
            minus = 0.25 * (cube[1, :, 1] + cube[1, :, 2] + cube[2, :, 0] + cube[2, :, 3])
            # For incoming: familiar=plus, conflict=minus; for earlier: familiar=minus, conflict=plus
            rel_fam[i] = 0.5 * (W_in @ plus) + 0.5 * (W_ea @ minus)
            rel_conf[i] = 0.5 * (W_in @ minus) + 0.5 * (W_ea @ plus)

        fam_tot = sum(rel_fam.values()) / 5.0
        conf_tot = sum(rel_conf.values()) / 5.0
        gap_tot = fam_tot - conf_tot
        fix_tot = 0.5 * (fam_tot + conf_tot)
        b_tot = sum(rel_B.values()) / 5.0
        for mi, mname in enumerate(metrics_list):
            def stats_vec(v):
                lo, hi = np.quantile(v[1:], [0.025, 0.975])
                return float(v[0]), float(lo), float(hi)
            fm, flo, fhi = stats_vec(fam_tot[:, mi])
            cm, clo, chi = stats_vec(conf_tot[:, mi])
            gm, glo, ghi = stats_vec(gap_tot[:, mi])
            xm, xlo, xhi = stats_vec(fix_tot[:, mi])
            bm, blo, bhi = stats_vec(b_tot[:, mi])
            summary_rows.append(dict(
                tag=tag, order=s, method=meth, metric=mname,
                fam=fm, fam_lo=flo, fam_hi=fhi,
                conf=cm, conf_lo=clo, conf_hi=chi,
                gap=gm, gap_lo=glo, gap_hi=ghi,
                fixed=xm, fixed_lo=xlo, fixed_hi=xhi,
                B=bm, B_lo=blo, B_hi=bhi,
            ))

    sdir = sim_dest(tag, s)
    sdir.mkdir(parents=True, exist_ok=False)
    sum_sha = grade858.write(sdir / 'summary.csv', summary_rows)
    out_sha = put(sdir / 'new_outcomes.json', new_outcomes)
    cert = put(sdir / 'checked.json', dict(
        tag=tag, order=s, job=os.environ.get('SLURM_JOB_ID', 'local'),
        plan=sha(pfile), decode_job=decode_job, decode_seal=sha(d_dec / 'sealed.json'),
        new_games=len(new_outcomes), audit_exact=exact_plan, audit_total=len(pdoc['audit']),
        summary_sha=sum_sha, new_outcomes_sha=out_sha, code=sha(Path(__file__)),
        elapsed=time.monotonic() - tic,
    ))
    print(f'\n=== CERTIFIED LIVE ALFWORLD SUMMARY ({tag}/order={s}) ===', cert, flush=True)
    print(f"{'Method':<15} {'Win_Fam':>8} {'Win_Conf':>8} {'Win_Gap':>9} {'Win_Fix':>8} {'Win_B':>8} {'Rout_Gap':>9}")
    rmap = {(r['method'], r['metric']): r for r in summary_rows}
    for meth in METHODS917:
        rw = rmap[(meth, 'win')]
        rr = rmap[(meth, 'routine')]
        print(f"{meth:<15} {rw['fam']*100:8.2f} {rw['conf']*100:8.2f} {rw['gap']*100:+9.2f} "
              f"{rw['fixed']*100:8.2f} {rw['B']*100:8.2f} {rr['gap']*100:+9.2f}")


if __name__ == '__main__':
    os.umask(0o077)
    cmd = sys.argv[1]
    {
        'preflight': preflight,
        'probe': run_probe,
        'verify_probe': verify_probe,
        'plan': build_plan,
        'decode': run_decode,
        'simulate': run_simulate_and_score,
    }[cmd](*sys.argv[2:])
