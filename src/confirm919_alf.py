"""Study 919 (ALFWorld): Locked independent confirmatory live-simulator transfer on the 352 untouched unseen-room games.

Uses frozen 856 A7 checkpoints (all 3 curriculum orders 1, 2, 3 x 3 arms B, X, Y x 5 transitions i=1..5)
with ZERO new training and ZERO modification to archives, banks, or controllers.
Evaluates raw, blank (Zhao+21), arch_prior (ours, zero-label archive PMD), batch_prior (transductive),
and oracle_routine via prefix-grammar decoding and live ALFWorld simulator execution + sim.verify replay.
"""
import sqlite3, os, sys, collections, itertools, math, time, json, csv, zipfile, contextlib, functools, tempfile, subprocess
import numpy as np
import alf917 as a917
import calibrate916 as cal916
import timeline547 as tl547
import rooms509 as r509
import rooms518 as r518
import descriptions589 as d589
import syntax605 as syn605
import behave666 as game666
from alf917 import ROOT, Path, hx, sha, put, load, t, panel, lib, ref, prev, fit, gen, cur, choose, design, FORMS, CAP, data, ARMS917, VIEWS917, NEUTRAL

DOC = ROOT / 'notes/919_confirmatory_pre.md'
OUT = ROOT / 'results/program/919/alf'
METHODS_ALF919 = ('raw', 'raw_routine', 'blank', 'arch_prior', 'batch_prior', 'oracle_routine')
AUDIT_N = 150


@contextlib.contextmanager
def transfer_games(keys, questions):
    """Confirmatory-only ALFWorld pool strictly limited to the sealed 352-game unseen-room transfer reserve."""
    approved = r518.panels()
    assert set(keys) <= set(approved['transfer']) and len(keys) == 352
    cache, fixtures = r518.ready()
    assert not (set(keys) & fixtures)
    names = {k: x['q'] for k, x in zip(keys, questions, strict=True)}
    orig_child = r518.child
    r518.child = functools.partial(lib.wording.worker, names)
    try:
        with tempfile.TemporaryDirectory() as loc:
            subprocess.run(['tar', 'xf', str(r518.PACK), '-C', loc], check=True)
            c = r518.Cluster(3, loc, cache, list(keys))
            r518.child = orig_child
            try:
                yield game666.lang.Session('home', c, names)
            finally:
                c.close()
    finally:
        r518.child = orig_child


def transfer_bundle_path():
    return OUT / 'transfer_bundle.json'


def prepare_transfer_bundle():
    """Lock the 352 untouched unseen-room ALFWorld transfer games (public metadata + private truth, zero dev/train overlap)."""
    tic = time.monotonic()
    tab = tl547.home.panels()
    t_keys = list(tab['transfer'])
    assert len(t_keys) == 352
    other = set(tab['bank']) | set(tab['development']) | set(tab['legacy']) | set(tab['probe'])
    assert not (set(t_keys) & other), 'Transfer reserve must be strictly disjoint from all dev/train panels!'
    # Check unseen rooms disjointness against 55 dev rooms
    _, dev_desc = lib.audit.enrolled()
    dev_rooms = {g['room'] for g in dev_desc.values()}

    recs = {}
    with zipfile.ZipFile(r509.GAME) as gf, zipfile.ZipFile(r509.TASK) as tf:
        for k in t_keys:
            rec = d589.read(k, gf, tf)
            recs[k] = rec
    t_rooms = sorted({r['room'] for r in recs.values()})
    assert len(t_rooms) == 10 and not (set(t_rooms) & dev_rooms), (t_rooms, set(t_rooms) & dev_rooms)

    # Extract initial visible places cleanly by resetting each transfer game once in rooms509
    questions = [dict(case=hx(k), key=k, q=d589.human(recs[k], 0)) for k in t_keys]
    public_rows = []
    truth_rows = {}
    with transfer_games(t_keys, questions) as env:
        for offset, block in game666.lang.core.slices(t_keys, 'home'):
            init = env.start(block)
            for k, (q, st) in zip(block, init, strict=True):
                assert q == d589.human(recs[k], 0) and st['score'] == 0 and not st['end']
                places = data.scene(st['obs'])
                cid = hx(k)
                public_rows.append(dict(
                    case=cid, path=k, q=q, places=places,
                    family=recs[k]['family'], room=recs[k]['room'],
                    reset=hx(st),
                ))
                truth_rows[cid] = dict(
                    flag=recs[k]['flag'], target=recs[k]['target'],
                    destination=recs[k]['destination'], family=recs[k]['family'],
                    room=recs[k]['room'],
                )
            env.finish()
    assert len(public_rows) == 352
    fams = collections.Counter(r['family'] for r in public_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    doc = dict(
        job=os.environ.get('SLURM_JOB_ID', 'local'),
        n=len(public_rows), rooms=t_rooms, families=dict(sorted(fams.items())),
        public=public_rows, truth=truth_rows,
        code=sha(Path(__file__)), elapsed=time.monotonic() - tic,
    )
    h = put(transfer_bundle_path(), doc)
    print('TRANSFER BUNDLE LOCKED:', len(public_rows), 'rooms:', len(t_rooms), 'families:', dict(sorted(fams.items())), h, flush=True)


def load_transfer_bundle():
    p = transfer_bundle_path()
    assert p.is_file(), f'Run prepare first: {p}'
    return load(p)


def active_transfer_for_release(bundle, s, i):
    """Return transfer games whose task family has arrived by release i in order s, plus incoming mask."""
    bank, _, _ = fit.state(s, i)
    routines = sorted(bank)
    # Map semantic routine label ('put', 'two', 'heat', 'cool', 'clean', 'light') -> release arrival index (0..5)
    # In fit.state(s, i), each release j introduces exactly one new routine!
    sem_arrival = {}
    for j in range(6):
        bj, _, _ = fit.state(s, j)
        for code_r in bj:
            sem = lib.label(dict(code=code_r, obj='a', place='b'))[0]
            if sem not in sem_arrival:
                sem_arrival[sem] = j
    assert len(sem_arrival) == 6 and set(sem_arrival.values()) == set(range(6))
    active_sems = {sem for sem, arr in sem_arrival.items() if arr <= i}
    sem_to_rid = {lib.label(dict(code=r, obj='a', place='b'))[0]: idx for idx, r in enumerate(routines)}
    rows = []
    incoming = []
    y_true = []
    for r in bundle['public']:
        tr = bundle['truth'][r['case']]
        if tr['flag'] in active_sems:
            rows.append(r)
            incoming.append(sem_arrival[tr['flag']] == i)
            y_true.append(sem_to_rid[tr['flag']])
    return rows, np.array(incoming, dtype=bool), np.array(y_true, dtype=np.int64), bank, routines


def release_prompts(tok, bundle, tag, s, i):
    """Build transfer (n_active x 4), archive (len(mem) x 4), and blank (3 x 4) prompts + routine trie tails."""
    rows, incoming, y_true, bank, routines = active_transfer_for_release(bundle, s, i)
    _, mem, _ = fit.state(s, i)
    tails = tok(routines, add_special_tokens=False).input_ids
    nl = tok.encode('\n', add_special_tokens=False)
    assert len(nl) == 1
    for r_code, tl in zip(routines, tails, strict=True):
        assert tok.decode(tl, clean_up_tokenization_spaces=False) == r_code

    test_msgs = []
    for r in rows:
        x = dict(key=r['case'], q=r['q'], places=r['places'])
        near = a917.safe_rank(x, mem)
        for f, w in VIEWS917:
            test_msgs.append(design.message(tag, x, bank, near if w == 'R' else [], f))

    mem_sorted = sorted(mem, key=lambda z: z['key'])
    arch_labels = [routines.index(z['call'].split(' | ')[0]) for z in mem_sorted]
    arch_msgs = []
    for z in mem_sorted:
        places = z.get('places')
        if places is None:
            places = data.scene(z['obs']) if 'obs' in z else []
        xz = dict(z, places=places)
        near_z = a917.safe_rank(xz, mem)
        for f, w in VIEWS917:
            arch_msgs.append(design.message(tag, xz, bank, near_z if w == 'R' else [], f))

    first_places = rows[0]['places']
    blank_msgs = []
    for q in NEUTRAL:
        xb = dict(key='blank_' + q, q=q, places=first_places)
        near_b = a917.safe_rank(xb, mem)
        for f, w in VIEWS917:
            blank_msgs.append(design.message(tag, xb, bank, near_b if w == 'R' else [], f))

    all_msgs = test_msgs + arch_msgs + blank_msgs
    seq = [gen.prepare(tok, q) for q in all_msgs]
    assert max(map(len, seq)) + sum(map(len, tails)) < 3980
    groups = list(a917.trie.groups(seq, tails))
    meta = dict(
        release=i, routines=routines, tails=hx(tails), lengths=[len(x) for x in tails],
        edges=nl, n_test=len(rows), n_arch=len(mem_sorted), n_blank=len(NEUTRAL),
        test_cases=[r['case'] for r in rows], arch_labels=arch_labels,
        arch_counts={str(k): v for k, v in collections.Counter(arch_labels).items()},
        inputs=hx(seq), groups=hx(groups), fee=a917.trie.costs(seq, tails, groups),
    )
    return seq, tails, groups, meta, bank, rows, incoming, y_true, test_msgs


def probe_home(tag, s, j):
    return ROOT / 'runs' / f'c919_alf_probe_{tag}_{s}_{j}'


def probe_dest(tag, s):
    return OUT / 'probe' / tag / s


def plan_dest(tag, s):
    return OUT / 'plan' / tag / s


def dec_home(tag, s, j):
    return ROOT / 'runs' / f'c919_alf_dec_{tag}_{s}_{j}'


def sim_dest(tag, s):
    return OUT / 'sim' / tag / s


def run_probe(tag, s):
    """GPU: Probe routine logp on transfer + archive + blank AND full grammar-constrained raw decode on transfer across i=1..5, all 3 arms."""
    import torch
    from transformers import LogitsProcessorList
    from schoollm import loadweights
    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    m = 'olmo' + tag[1]
    bundle = load_transfer_bundle()
    d = probe_home(tag, s, j)
    d.mkdir(parents=True, exist_ok=False)
    sig = dict(tag=tag, order=s, bundle=sha(transfer_bundle_path()),
               files={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__)),
                      str(DOC.resolve().relative_to(ROOT)): sha(DOC)})
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a0 = design.config(tag, s, 'B')
    r = t.actor(m, d, a0.seed, a0.lr)
    tr = panel.FixedSize(r.tok)
    eos = tr.eos_token_id
    pad = tr.pad_token_id

    prompts_i = {}
    decoders_i = {}
    for i in range(1, 6):
        seq, tails, groups, meta, bank, rows, incoming, y_true, test_msgs = release_prompts(tr, bundle, tag, s, i)
        prompts_i[i] = (seq, tails, groups, meta, bank, rows, test_msgs)
        dec = design.base.Decoder(bank, 'F')
        dec.init(tr)
        decoders_i[i] = dec

    refs = {}
    checks = {}
    stats = {}
    raw_plans = {}
    for arm in ARMS917:
        for i in range(1, 6):
            seq, tails, groups, meta, bank, rows, test_msgs = prompts_i[i]
            obj = a917.adapter_ref(tag, s, arm, i)
            refs[f'{arm}_{i}'] = obj
            p = ROOT / obj['file']
            assert sha(p) == obj['adapter']
            loadweights(r, p)
            r.net.eval()
            net = r.net.get_base_model()
            n_r = len(tails)
            with torch.inference_mode():
                layout = a917.trie.program(tails, meta['edges'])
                if f'{arm}_{i}' not in checks and arm == 'B' and i in (1, 5):
                    checks[f'{arm}_{i}'] = a917.trie.test(r, seq[:200], tails, meta, layout)
                scores = torch.full((len(seq), n_r), float('nan'), device='cuda', dtype=torch.float32)
                for bi, b in enumerate(groups):
                    scores[b] = a917.trie.compute(r, [seq[k] for k in b], layout, (arm == 'B' and bi == 0 and i == 1))
                z = scores.cpu().numpy()
                probs = np.exp(z.astype(np.float64)).sum(axis=-1)
                assert np.isfinite(z).all() and float(z.max()) < 1e-5 and float(probs.min()) > 0 and float(probs.max()) <= 1.0001
                n_t = meta['n_test'] * 4
                n_a = meta['n_arch'] * 4
                np.save(d / f'{arm}_{i}_test.npy', z[:n_t].reshape(meta['n_test'], 4, n_r), allow_pickle=False)
                np.save(d / f'{arm}_{i}_arch.npy', z[n_t:n_t + n_a].reshape(meta['n_arch'], 4, n_r), allow_pickle=False)
                np.save(d / f'{arm}_{i}_blank.npy', z[n_t + n_a:].reshape(meta['n_blank'], 4, n_r), allow_pickle=False)
                stats[f'{arm}_{i}'] = dict(min=float(probs.min()), mean=float(probs.mean()), max=float(probs.max()),
                                           n_test=meta['n_test'])

                # Full unconstrained grammar-constrained raw decoding on transfer test prompts
                enc_t = {idx: seq[idx] for idx in range(n_t)}
                dec_gram = decoders_i[i].grammar
                arm_raw = {}
                for pack in gen.groups(enc_t, CAP, 22528):
                    width = len(enc_t[pack[-1]])
                    x = [[pad] * (width - len(enc_t[k])) + enc_t[k] for k in pack]
                    att = [[0] * (width - len(enc_t[k])) + [1] * len(enc_t[k]) for k in pack]
                    lp = LogitsProcessorList([syn605.Force(dec_gram, width, eos, pad)])
                    y = net.generate(
                        input_ids=torch.tensor(x, device='cuda'),
                        attention_mask=torch.tensor(att, device='cuda'),
                        logits_processor=lp,
                        use_cache=True, do_sample=False, num_beams=1,
                        max_new_tokens=CAP, eos_token_id=eos, pad_token_id=pad,
                        return_dict_in_generate=False,
                    )
                    for k, g in zip(pack, y[:, width:].cpu().tolist(), strict=True):
                        s_tok = g[:g.index(eos) + 1]
                        plain = tr.decode(s_tok, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        call = design.base.interpret(plain, bank, 'F')
                        ci, vi = divmod(k, 4)
                        arm_raw[f'{ci}:{vi}'] = call
                assert len(arm_raw) == n_t
                raw_plans[f'{arm}_{i}'] = arm_raw
            print(f'alf919_probe {tag}/{s} {arm} i={i} n={meta["n_test"]} ({round(time.monotonic()-timer, 1)}s)', flush=True)
    tr.check()
    raw_sha = put(d / 'raw_plans.json', raw_plans)
    npy_shas = {f.name: sha(f) for f in sorted(d.glob('*.npy'))}
    print('sealed', put(d / 'sealed.json', dict(
        tag=tag, order=s, job=j, sig=sig, code=code, env=sha(d / 'environment.json'),
        refs=refs, checks=checks, stats=stats, npy_shas=npy_shas, raw_sha=raw_sha,
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated(),
    )), flush=True)


def verify_and_plan(tag, s, probe_job):
    """CPU: Verify probe + raw plans, compute locked offsets (blank, arch_prior, batch_prior), build deduplicated calibrated prefix-decode plan."""
    tic = time.monotonic()
    bundle = load_transfer_bundle()
    d = probe_home(tag, s, probe_job)
    z = load(d / 'sealed.json')
    assert (z['tag'], z['order'], z['job']) == (tag, s, probe_job)
    assert z['sig']['bundle'] == sha(transfer_bundle_path())
    assert z['raw_sha'] == sha(d / 'raw_plans.json')
    for fn, h in z['npy_shas'].items():
        assert sha(d / fn) == h
    for k, chks in z['checks'].items():
        for nm, r in zip(('direct', 'reversed'), chks, strict=True):
            assert r['test'] == nm and r['checked'] <= 200 * 6 and r['mean'] < 0.1 and r['maximum'] < 0.65
    raw_plans = load(d / 'raw_plans.json')

    preds = {}
    offsets = {}
    tasks = set()
    reusable = []
    for i in range(1, 6):
        rows, incoming, y_true, bank, routines = active_transfer_for_release(bundle, s, i)
        n_r = len(routines)
        r_to_idx = {r: idx for idx, r in enumerate(routines)}
        for arm in ARMS917:
            assert a917.adapter_ref(tag, s, arm, i) == z['refs'][f'{arm}_{i}']
            L_test = np.load(d / f'{arm}_{i}_test.npy', allow_pickle=False).astype(np.float64)
            L_arch = np.load(d / f'{arm}_{i}_arch.npy', allow_pickle=False).astype(np.float64)
            L_blank = np.load(d / f'{arm}_{i}_blank.npy', allow_pickle=False).astype(np.float64)
            assert L_test.shape == (len(rows), 4, n_r)
            arm_raw = raw_plans[f'{arm}_{i}']
            raw_rid = np.zeros((len(rows), 4), dtype=np.int64)
            for ci in range(len(rows)):
                for vi in range(4):
                    raw_rid[ci, vi] = r_to_idx[arm_raw[f'{ci}:{vi}'].split(' | ')[0]]
            preds[f'raw_{arm}_{i}'] = raw_rid
            for meth in METHODS_ALF919[1:]:
                preds[f'{meth}_{arm}_{i}'] = np.zeros((len(rows), 4), dtype=np.int64)
            offsets[f'{arm}_{i}'] = {}
            for vi, (f, w) in enumerate(VIEWS917):
                u_blank = cal916.fit_blank(L_blank[:, vi, :])
                u_ap, err_ap = cal916.fit_prior(L_arch[:, vi, :])
                u_bp, err_bp = cal916.fit_prior(L_test[:, vi, :])
                offsets[f'{arm}_{i}'][f + w] = dict(blank=u_blank.tolist(), arch_prior=u_ap.tolist(),
                                                    batch_prior=u_bp.tolist(), err_ap=err_ap, err_bp=err_bp)
                preds[f'raw_routine_{arm}_{i}'][:, vi] = L_test[:, vi, :].argmax(axis=1)
                preds[f'blank_{arm}_{i}'][:, vi] = (L_test[:, vi, :] + u_blank[None, :]).argmax(axis=1)
                preds[f'arch_prior_{arm}_{i}'][:, vi] = (L_test[:, vi, :] + u_ap[None, :]).argmax(axis=1)
                preds[f'batch_prior_{arm}_{i}'][:, vi] = (L_test[:, vi, :] + u_bp[None, :]).argmax(axis=1)
                preds[f'oracle_routine_{arm}_{i}'][:, vi] = y_true
            # Collect changed (arm, i, vi, ci, rid) pairs
            for ci in range(len(rows)):
                for vi in range(4):
                    orig_r = int(raw_rid[ci, vi])
                    seen_rids = set()
                    for meth in METHODS_ALF919[1:]:
                        rid = int(preds[f'{meth}_{arm}_{i}'][ci, vi])
                        seen_rids.add(rid)
                    for rid in seen_rids:
                        if rid == orig_r:
                            reusable.append((arm, i, vi, ci, rid))
                        else:
                            tasks.add((arm, i, vi, ci, rid))
    rng = np.random.default_rng(int(hx(['audit919_alf', tag, s])[:8], 16))
    aidx = sorted(rng.choice(len(reusable), size=min(AUDIT_N, len(reusable)), replace=False).tolist()) if reusable else []
    audit = [list(reusable[k]) for k in aidx]
    for item in audit:
        tasks.add(tuple(item))
    task_list = [list(x) for x in sorted(tasks)]

    pdir = plan_dest(tag, s)
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez(pdir / 'preds.npz', **preds)
    plan_doc = dict(
        tag=tag, order=s, probe_job=probe_job, probe_sealed=sha(d / 'sealed.json'),
        bundle=sha(transfer_bundle_path()), verifier=os.environ.get('SLURM_JOB_ID', 'local'),
        n_tasks=len(task_list), n_audit=len(audit), n_reusable=len(reusable),
        tasks=task_list, audit=audit, offsets=offsets, preds_sha=sha(pdir / 'preds.npz'),
        code=sha(Path(__file__)), elapsed=time.monotonic() - tic,
    )
    h = put(pdir / 'plan.json', plan_doc)
    print(f'ALF919 PLAN SEALED {tag}/{s}: tasks={len(task_list)} audit={len(audit)} reusable={len(reusable)} {h}', flush=True)


def run_decode_cal(tag, s):
    """GPU: Prefix-conditioned grammar decoding for changed ALFWorld transfer routines + 150-sample determinism audit."""
    import torch
    from transformers import LogitsProcessorList
    from schoollm import loadweights
    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    m = 'olmo' + tag[1]
    bundle = load_transfer_bundle()
    pfile = plan_dest(tag, s) / 'plan.json'
    pdoc = load(pfile)
    d = dec_home(tag, s, j)
    d.mkdir(parents=True, exist_ok=False)
    sig = dict(tag=tag, order=s, plan=sha(pfile), files={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__))})
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a0 = design.config(tag, s, 'B')
    r = t.actor(m, d, a0.seed, a0.lr)
    tr = panel.FixedSize(r.tok)
    arg_grammar = a917.build_arg_grammar(tr)
    nl = tr.encode('\n', add_special_tokens=False)
    eos = tr.eos_token_id
    pad = tr.pad_token_id

    by_ai = collections.defaultdict(list)
    for arm, i, vi, ci, rid in pdoc['tasks']:
        by_ai[(arm, i)].append((vi, ci, rid))

    prompts_i = {}
    banks_i = {}
    tails_i = {}
    for i in range(1, 6):
        seq, tails, _, meta, bank, rows, _, _, _ = release_prompts(tr, bundle, tag, s, i)
        banks_i[i] = bank
        tails_i[i] = tails
        prompts_i[i] = [[seq[ci * 4 + vi] for vi in range(4)] for ci in range(meta['n_test'])]

    outputs = {}
    refs = {}
    for (arm, i), items in sorted(by_ai.items()):
        obj = a917.adapter_ref(tag, s, arm, i)
        refs[f'{arm}_{i}'] = obj
        p = ROOT / obj['file']
        assert sha(p) == obj['adapter']
        loadweights(r, p)
        r.net.eval()
        net = r.net.get_base_model()
        encoded = {idx: prompts_i[i][ci][vi] + tails_i[i][rid] + nl for idx, (vi, ci, rid) in enumerate(items)}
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
                    s_tok = g[:g.index(eos) + 1]
                    vi, ci, rid = items[k]
                    full_seq = tails_i[i][rid] + nl + s_tok
                    plain = tr.decode(full_seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    call = design.base.interpret(plain, banks_i[i], 'F')
                    outputs[f'{arm}:{i}:{vi}:{ci}:{rid}'] = dict(text=call, seq=full_seq)
        print(f'alf919_dec {tag}/{s} {arm} i={i} n={len(items)} ({round(time.monotonic()-timer, 1)}s)', flush=True)
    tr.check()
    out_sha = put(d / 'outputs.json', outputs)
    print('sealed', put(d / 'sealed.json', dict(
        tag=tag, order=s, job=j, sig=sig, code=code, env=sha(d / 'environment.json'),
        refs=refs, n=len(outputs), out_sha=out_sha,
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated(),
    )), flush=True)


def run_sim_and_score(tag, s, decode_job):
    """CPU: Verify determinism audit, execute ALL unique transfer commands in live ALFWorld simulator + sim.verify, score with 10-unseen-room cluster bootstrap."""
    tic = time.monotonic()
    bundle = load_transfer_bundle()
    pfile = plan_dest(tag, s) / 'plan.json'
    pdoc = load(pfile)
    npz = np.load(plan_dest(tag, s) / 'preds.npz')
    d_probe = probe_home(tag, s, pdoc['probe_job'])
    assert sha(d_probe / 'sealed.json') == pdoc['probe_sealed']
    raw_plans = load(d_probe / 'raw_plans.json')
    d_dec = dec_home(tag, s, decode_job)
    z_dec = load(d_dec / 'sealed.json')
    assert z_dec['sig']['plan'] == sha(pfile) and z_dec['out_sha'] == sha(d_dec / 'outputs.json')
    dec_out = load(d_dec / 'outputs.json')
    assert len(dec_out) == pdoc['n_tasks']

    # Determinism audit
    exact_plan = 0
    for arm, i, vi, ci, rid in pdoc['audit']:
        ks = f'{arm}:{i}:{vi}:{ci}:{rid}'
        if dec_out[ks]['text'] == raw_plans[f'{arm}_{i}'][f'{ci}:{vi}']:
            exact_plan += 1
    print(f'audit919_alf det {tag}/{s}: {exact_plan}/{len(pdoc["audit"])}', flush=True)
    if pdoc['audit']:
        assert exact_plan >= int(0.95 * len(pdoc['audit']))

    # Collect EVERY unique (i, case, form) across raw_plans and dec_out
    by_case_path = {r['case']: r['path'] for r in bundle['public']}
    needed_by_i = {str(i): {} for i in range(1, 6)}
    raw_code_map = {}
    dec_code_map = {}
    rows_by_i = {}
    inc_by_i = {}
    for i in range(1, 6):
        rows, incoming, y_true, bank, routines = active_transfer_for_release(bundle, s, i)
        rows_by_i[i] = rows
        inc_by_i[i] = incoming
        for arm in ARMS917:
            arm_raw = raw_plans[f'{arm}_{i}']
            for ci, r in enumerate(rows):
                u = r['case']
                for vi in range(4):
                    txt = arm_raw[f'{ci}:{vi}']
                    form_obj = lib.decode(txt, bank)
                    assert form_obj and lib.emit(form_obj) == txt
                    code = hx([str(i), u, form_obj])
                    needed_by_i[str(i)][code] = dict(case=u, form=form_obj)
                    raw_code_map[(arm, i, vi, ci)] = code
    for ks, rec in dec_out.items():
        arm, i_s, vi_s, ci_s, rid_s = ks.split(':')
        i, ci = int(i_s), int(ci_s)
        bank, _, _ = fit.state(s, i)
        u = rows_by_i[i][ci]['case']
        form_obj = lib.decode(rec['text'], bank)
        assert form_obj and lib.emit(form_obj) == rec['text']
        code = hx([str(i), u, form_obj])
        needed_by_i[str(i)][code] = dict(case=u, form=form_obj)
        dec_code_map[ks] = code

    total_sims = sum(len(v) for v in needed_by_i.values())
    print(f'sim919_alf {tag}/{s}: {total_sims} unique unseen-room trajectories to execute & verify live', flush=True)

    t_keys = [r['path'] for r in bundle['public']]
    t_qs = [dict(case=r['case'], q=r['q']) for r in bundle['public']]
    actors = {str(i): lib.remember(sum([fit.released(s, j) for j in range(i + 1)], [])) for i in range(1, 6)}
    outcomes = {}
    with transfer_games(t_keys, t_qs) as env:
        for k, jobs in needed_by_i.items():
            if not jobs:
                continue
            locator = lib.Locator('memory', actors[k])
            for offset, block in game666.lang.core.slices(list(jobs), 'home'):
                bkeys = [by_case_path[jobs[x]['case']] for x in block]
                init = env.start(bkeys)
                forms = [jobs[x]['form'] for x in block]
                rows_exec = lib.execute(env, bkeys, init, forms, locator)
                env.finish()
                init2 = env.start(bkeys)
                rows_ver = game666.sim.verify(env, bkeys, init2, forms, locator, rows_exec)
                env.finish()
                assert rows_exec == rows_ver
                for x, row in zip(block, rows_exec, strict=True):
                    outcomes[x] = row
            print(f'sim919_alf {tag}/{s} release {k} done & verified: {len(jobs)} ({round(time.monotonic()-tic, 1)}s)', flush=True)

    sdir = sim_dest(tag, s)
    sdir.mkdir(parents=True, exist_ok=True)
    out_sha = put(sdir / 'outcomes.json', outcomes)

    # Score with 10,000 unseen-room cluster bootstrap draws (10 unseen rooms)
    rooms_all = bundle['rooms']
    assert len(rooms_all) == 10
    room_to_id = {rm: idx for idx, rm in enumerate(rooms_all)}
    rng = np.random.default_rng(70919)
    boot_w = rng.multinomial(10, [0.1] * 10, size=10000).astype(np.float64)

    metrics_list = ('win', 'routine', 'item', 'place', 'joint', 'at15', 'steps')
    summary_rows = []
    for meth in METHODS_ALF919:
        rel_fam = {r: np.zeros((10001, len(metrics_list))) for r in range(1, 6)}
        rel_conf = {r: np.zeros((10001, len(metrics_list))) for r in range(1, 6)}
        rel_B = {r: np.zeros((10001, len(metrics_list))) for r in range(1, 6)}
        for i in range(1, 6):
            rows = rows_by_i[i]
            incoming = inc_by_i[i]
            rids = np.array([room_to_id[r['room']] for r in rows], dtype=np.int64)
            def make_w(mask):
                w = np.ones((10001, len(rows)), dtype=np.float64)
                w[1:] = boot_w[:, rids]
                w[:, ~mask] = 0.0
                s_w = w.sum(axis=1, keepdims=True)
                # Guard against rare 10-room bootstrap draw missing a single rare family
                zero = (s_w[:, 0] == 0)
                if zero.any():
                    w[zero] = mask.astype(np.float64)
                    s_w = w.sum(axis=1, keepdims=True)
                return w / s_w
            W_in = make_w(incoming)
            W_ea = make_w(~incoming)
            cube = np.zeros((3, len(rows), 4, len(metrics_list)), dtype=np.float64)
            for ai, arm in enumerate(ARMS917):
                arr = npz[f'{meth}_{arm}_{i}']
                for ci, r in enumerate(rows):
                    u = r['case']
                    tr_g = bundle['truth'][u]
                    target = (tr_g['flag'], tr_g['target'], tr_g['destination'])
                    for vi in range(4):
                        rid = int(arr[ci, vi])
                        ks = f'{arm}:{i}:{vi}:{ci}:{rid}'
                        code = raw_code_map[(arm, i, vi, ci)] if (meth == 'raw' or ks not in dec_code_map) else dec_code_map[ks]
                        out = outcomes[code]
                        form_obj = needed_by_i[str(i)][code]['form']
                        pred_t = lib.label(form_obj)
                        win = float(out['win'])
                        steps = float(out['steps'])
                        at15 = float(out['win'] and out['steps'] <= 15)
                        rt = float(pred_t[0] == target[0])
                        it = float(pred_t[1] == target[1])
                        pl = float(pred_t[2] == target[2])
                        jt = float(pred_t == target)
                        cube[ai, ci, vi] = [win, rt, it, pl, jt, at15, steps]
            # Aggregate per-release equal(incoming, earlier)
            fam_acc = np.zeros((10001, len(metrics_list)))
            conf_acc = np.zeros((10001, len(metrics_list)))
            for ai, arm in enumerate(('X', 'Y'), start=1):
                for vi, (f, w) in enumerate(VIEWS917):
                    plus = ((f == 'F' and w == 'D') or (f == 'L' and w == 'R')) if arm == 'X' else ((f == 'F' and w == 'R') or (f == 'L' and w == 'D'))
                    in_v = W_in @ cube[ai, :, vi, :]
                    ea_v = W_ea @ cube[ai, :, vi, :]
                    if plus:
                        fam_acc += in_v / 4.0
                        conf_acc += ea_v / 4.0
                    else:
                        conf_acc += in_v / 4.0
                        fam_acc += ea_v / 4.0
            rel_fam[i] = fam_acc / 2.0
            rel_conf[i] = conf_acc / 2.0
            b_in = sum(W_in @ cube[0, :, vi, :] for vi in range(4)) / 4.0
            b_ea = sum(W_ea @ cube[0, :, vi, :] for vi in range(4)) / 4.0
            rel_B[i] = (b_in + b_ea) / 2.0

        fam_all = sum(rel_fam.values()) / 5.0
        conf_all = sum(rel_conf.values()) / 5.0
        gap_all = fam_all - conf_all
        fix_all = (fam_all + conf_all) / 2.0
        B_all = sum(rel_B.values()) / 5.0
        for mi, mname in enumerate(metrics_list):
            def pack_ci(vec):
                lo, hi = np.quantile(vec[1:], [0.025, 0.975])
                return float(vec[0]), float(lo), float(hi)
            fm, flo, fhi = pack_ci(fam_all[:, mi])
            cm, clo, chi = pack_ci(conf_all[:, mi])
            gm, glo, ghi = pack_ci(gap_all[:, mi])
            xm, xlo, xhi = pack_ci(fix_all[:, mi])
            bm, blo, bhi = pack_ci(B_all[:, mi])
            summary_rows.append(dict(
                tag=tag, order=s, method=meth, metric=mname,
                fam=fm, fam_lo=flo, fam_hi=fhi,
                conf=cm, conf_lo=clo, conf_hi=chi,
                gap=gm, gap_lo=glo, gap_hi=ghi,
                fixed=xm, fixed_lo=xlo, fixed_hi=xhi,
                B=bm, B_lo=blo, B_hi=bhi,
            ))

    cols = list(summary_rows[0].keys())
    with (sdir / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary_rows)
    sum_sha = sha(sdir / 'summary.csv')
    stamp = put(sdir / 'checked.json', dict(
        tag=tag, order=s, job=os.environ.get('SLURM_JOB_ID', 'local'),
        decode_job=decode_job, probe_job=pdoc['probe_job'],
        n_sims=len(outcomes), audit_exact=exact_plan, audit_n=len(pdoc['audit']),
        plan=sha(pfile), outcomes=out_sha, summary=sum_sha, elapsed=time.monotonic() - tic,
    ))
    print(f'=== CONFIRMATORY 919 ALFWORLD UNSEEN-ROOM TRANSFER {tag} ORDER {s} (sims={len(outcomes)}) ===')
    for r in summary_rows:
        if r['metric'] in ('win', 'routine'):
            print(f"  {r['metric']:7s} {r['method']:14s}: fam={r['fam']*100:5.2f} conf={r['conf']*100:5.2f} gap={r['gap']*100:+6.2f}[{r['gap_lo']*100:+6.2f},{r['gap_hi']*100:+6.2f}] fixed={r['fixed']*100:5.2f} B={r['B']*100:5.2f}")
    print('SIM919_ALF_CERTIFIED', tag, s, stamp, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    cmd = sys.argv[1]
    {
        'prepare': prepare_transfer_bundle,
        'probe': run_probe,
        'plan': verify_and_plan,
        'decode': run_decode_cal,
        'sim': run_sim_and_score,
    }[cmd](*sys.argv[2:])
