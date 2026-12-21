"""Study 916a/d: Score 50 API name prefixes on archive + blank prompts (834/842) and 878 self-training checkpoints."""
import sqlite3, os, sys, collections, itertools, math, time
import numpy as np
import input913 as src
import name914 as scores914
import source880 as st_src
import carry883 as st_run
from input913 import ROOT, Path, sha, hx, put, load, trie, panel, t, gen, ARMS, STUDIES, VIEWS

DOC = ROOT / 'notes/916_pre.md'
OUT = ROOT / 'results/program/916'
NEUTRAL = ('N/A', '', '[MASK]')


def msg_fn(s):
    return src.menus.src.basic.message if s == 'A' else src.orders.src.message


def safe_message(s, q, v):
    fn = msg_fn(s)
    if src.menus.src.basic.old.split.vocab(q):
        return fn(3, q, v)
    names = src.menus.src.old.state(3)[0]
    if s == 'A':
        shown = names if v in ('F', 'L') else []
    else:
        shown = names if v in ('F', 'L') else names[::-1]
    docs = sorted(src.menus.src.memory(3), key=lambda r: r['key'])[:2] if v in ('R', 'L') else []
    return src.menus.src.old.message(q, shown, docs)


def st_subsets(m):
    assert m in ('olmo7', 'olmo1')
    return {'1': ARMS[:4], '2': ARMS[4:]} if m == 'olmo7' else {'0': ARMS}


def arch_inputs(tok, m, s):
    u = STUDIES[s]
    a = u.config(m, '0', 'B')
    _, tails, _, info = src.old.inputs(tok, s)
    names = src.menus.src.old.state(3)[0]
    assert info['names'] == list(map(hx, names)) and info['tails'] == hx(tails)
    store = sorted(src.menus.src.memory(3), key=lambda x: x['key'])
    assert len(store) == 100 and collections.Counter(x['action'] for x in store) == {nm: 2 for nm in names}
    labels = [names.index(x['action']) for x in store]
    msgs_all, routes_all = u.src.questions(a, 3)
    arch_msgs = []
    for x in store:
        for v in VIEWS:
            q = safe_message(s, x['q'], v)
            assert q == msgs_all[routes_all[x['key']][v]], (s, x['key'], v)
            arch_msgs.append(q)
    blank_msgs = [safe_message(s, q, v) for q in NEUTRAL for v in VIEWS]
    all_msgs = arch_msgs + blank_msgs
    seq = tok([gen.chat(tok, q) for q in all_msgs], add_special_tokens=False).input_ids
    assert len(seq) == 412 and max(map(len, seq)) + sum(map(len, tails)) < 3980
    if s == 'O':
        for i in range(0, len(seq), 4):
            for j in (i, i + 2):
                assert collections.Counter(seq[j]) == collections.Counter(seq[j + 1])
    groups = list(trie.groups(seq, tails))
    meta = dict(
        names=info['names'], tails=hx(tails), lengths=info['lengths'], edges=info['edges'],
        archive_keys=[x['key'] for x in store], archive_labels=labels, neutral=list(NEUTRAL),
        inputs=hx(seq), groups=hx(groups), fee=trie.costs(seq, tails, groups),
        n_arch=400, n_blank=12,
    )
    return seq, tails, groups, meta


def st_inputs(tok, m):
    _, tails, _, info = src.old.inputs(tok, 'A')
    names = src.menus.src.old.state(3)[0]
    assert info['names'] == list(map(hx, names)) and info['tails'] == hx(tails)
    # 460 disjoint 878 'end' requests in canonical key order
    tasks = st_src.source.questions('end')
    assert len(tasks) == 460
    end_msgs_map, end_pairs, end_proof = st_src.rollout('end')
    record = load(st_src.path(m))
    assert hx(end_proof) == hx(record['suites']['end']['proof'])
    end_keys = [x['key'] for x in tasks]
    end_msgs = [end_msgs_map[end_pairs[k][v]] for k in end_keys for v in VIEWS]
    # 100 archive records + 3 neutral
    store = sorted(src.menus.src.memory(3), key=lambda x: x['key'])
    assert len(store) == 100
    labels = [names.index(x['action']) for x in store]
    arch_msgs = [safe_message('A', x['q'], v) for x in store for v in VIEWS]
    blank_msgs = [safe_message('A', q, v) for q in NEUTRAL for v in VIEWS]
    all_msgs = end_msgs + arch_msgs + blank_msgs
    seq = tok([gen.chat(tok, q) for q in all_msgs], add_special_tokens=False).input_ids
    assert len(seq) == 460 * 4 + 400 + 12 == 2252
    assert max(map(len, seq)) + sum(map(len, tails)) < 3980
    groups = list(trie.groups(seq, tails))
    meta = dict(
        names=info['names'], tails=hx(tails), lengths=info['lengths'], edges=info['edges'],
        end_keys=end_keys, end_proof=hx(end_proof),
        archive_keys=[x['key'] for x in store], archive_labels=labels, neutral=list(NEUTRAL),
        inputs=hx(seq), groups=hx(groups), fee=trie.costs(seq, tails, groups),
        n_end=1840, n_arch=400, n_blank=12,
    )
    return seq, tails, groups, meta


def st_adapter(m, branch, v):
    assert branch in ('0', 'T2', 'U2') and v in ARMS
    if branch == '0':
        z = st_src.parent(m, v)
        p = ROOT / z['path']
        assert sha(p) == z['sha']
        return dict(branch=branch, v=v, file=z['path'], adapter=z['sha'], proof=z['proof'], seed=src.menus.config(m, '0', v).seed)
    rule = branch[0]
    _, _, sig, _ = st_run.identity(m, v)
    chk_file = st_run.dest(m, v, rule) / 'checked.json'
    chk = load(chk_file)
    d, z = st_run.origin(m, v, rule, chk['gpu'], sig)
    p = d / 'two.safetensors'
    assert sha(p) == z['adapters'][1] and chk['original'] == sha(d / 'sealed.json')
    return dict(branch=branch, v=v, file=str(p.relative_to(ROOT)), adapter=z['adapters'][1],
                proof=sha(chk_file), gpu_job=chk['gpu'], seed=src.menus.config(m, '0', v).seed)


def inspect_block(arr, arms, n_rows):
    assert arr.shape == (len(arms), n_rows, 50) and np.isfinite(arr).all() and arr.max() < 1e-5
    mass = np.exp(arr.astype(np.float64)).sum(-1)
    assert np.all(mass <= 1.0001) and np.all(mass > 0)
    return {a: dict(min=float(row.min()), mean=float(row.mean()), max=float(row.max()), excess=int((row > 1).sum()))
            for a, row in zip(arms, mass, strict=True)}


def arch_pins(m, s):
    sig = src.pins(m, s)
    f = src.loc(m, s)
    assert load(f)['sig'] == sig
    for p in (f, DOC, Path(__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))] = sha(p)
    return sig


def st_pins(m, branch):
    sig = src.pins(m, 'A')
    for p in (src.loc(m, 'A'), st_src.path(m), Path(st_src.__file__), Path(st_run.__file__), DOC, Path(__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))] = sha(p)
    sig['branch'] = branch
    return sig


def arch_home(m, s, j):
    return ROOT / 'runs' / f'probe916_arch_{m}_{s}_{j}'


def arch_dest(m, s):
    return OUT / 'archive' / m / s


def st_home(m, branch, part, j):
    return ROOT / 'runs' / f'probe916_st_{m}_{branch}_{part}_{j}'


def st_dest(m, branch, part):
    return OUT / 'selftrain' / m / branch / part


def run_archive(m, s):
    import torch
    from schoollm import loadweights
    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    sig = arch_pins(m, s)
    d = arch_home(m, s, j)
    d.mkdir(parents=True, exist_ok=False)
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    u = STUDIES[s]
    a = u.config(m, '0', ARMS[0])
    r = t.actor(m, d, a.seed, a.lr)
    tr = panel.FixedSize(r.tok)
    seq, tails, groups, meta = arch_inputs(tr, m, s)
    tr.check()
    cert = load(src.loc(m, s))
    states = {v: cert['models'][v] for v in ARMS}
    raw = []
    checks = {}
    for v in ARMS:
        obj = states[v]
        p = ROOT / obj['file']
        assert obj['seed'] == a.seed and sha(p) == obj['adapter']
        loadweights(r, p)
        r.net.eval()
        with torch.inference_mode():
            layout = trie.program(tails, meta['edges'])
            checks[v] = trie.test(r, seq, tails, meta, layout)
            scores = torch.full((len(seq), 50), float('nan'), device='cuda', dtype=torch.float32)
            for i, b in enumerate(groups):
                scores[b] = trie.compute(r, [seq[k] for k in b], layout, not i)
            z = scores.cpu().numpy()
            raw.append(z)
            print('arch', m, s, v, inspect_block(z[None], [v], 412), round(time.monotonic() - timer, 2), flush=True)
    x = np.stack(raw)
    arch_arr = x[:, :400, :].reshape(len(ARMS), 100, 4, 50)
    blank_arr = x[:, 400:, :].reshape(len(ARMS), 3, 4, 50)
    stats = inspect_block(x, ARMS, 412)
    np.save(d / 'arch_logp.npy', arch_arr, allow_pickle=False)
    np.save(d / 'blank_logp.npy', blank_arr, allow_pickle=False)
    assert sig == arch_pins(m, s)
    print('sealed', put(d / 'sealed.json', dict(
        mode='archive', model=m, s=s, job=j, sig=sig, code=code, env=sha(d / 'environment.json'),
        metadata=hx(meta), refs=states, checks=checks, stats=stats,
        arch_sha=sha(d / 'arch_logp.npy'), blank_sha=sha(d / 'blank_logp.npy'),
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated()
    )), flush=True)


def verify_archive(m, s, j):
    d = arch_home(m, s, j)
    z = load(d / 'sealed.json')
    assert (z['mode'], z['model'], z['s'], z['job']) == ('archive', m, s, j) and arch_pins(m, s) == z['sig']
    assert z['code'] == sha(d / 'source.tar.gz') and z['env'] == sha(d / 'environment.json')
    assert z['arch_sha'] == sha(d / 'arch_logp.npy') and z['blank_sha'] == sha(d / 'blank_logp.npy')
    env = load(d / 'environment.json')
    assert env['model'] == load(ROOT / 'env' / (m + '.json')) and env['rank'] == 8 and env['target'] == 'full'
    arch_arr = np.load(d / 'arch_logp.npy', allow_pickle=False)
    blank_arr = np.load(d / 'blank_logp.npy', allow_pickle=False)
    assert arch_arr.shape == (7, 100, 4, 50) and blank_arr.shape == (7, 3, 4, 50)
    x = np.concatenate([arch_arr.reshape(7, 400, 50), blank_arr.reshape(7, 12, 50)], axis=1)
    assert inspect_block(x, ARMS, 412) == z['stats']
    tr = panel.FixedSize(t.tokenizer(m))
    _, _, _, meta = arch_inputs(tr, m, s)
    tr.check()
    assert z['metadata'] == hx(meta)
    cert = load(src.loc(m, s))
    for v, row in zip(ARMS, x, strict=True):
        assert src.adapter(m, s, v) == cert['models'][v] == z['refs'][v]
        for c, r in zip(('direct', 'reversed'), z['checks'][v], strict=True):
            assert r['test'] == c and r['checked'] == 200 and r['mean'] < 0.1 and r['maximum'] < 0.65
        ind = [math.fsum(math.exp(float(p)) for p in q) for q in row]
        assert min(ind) > 0 and max(ind) <= 1.0001
        assert abs(math.fsum(ind) / len(row) - z['stats'][v]['mean']) < 1e-10
    dest = arch_dest(m, s)
    dest.mkdir(parents=True, exist_ok=False)
    print('verified', put(dest / 'checked.json', dict(
        job=j, verified=os.environ['SLURM_JOB_ID'], sealed=sha(d / 'sealed.json'),
        arch_sha=z['arch_sha'], blank_sha=z['blank_sha']
    )), flush=True)


def access_archive(m, s):
    f = arch_dest(m, s) / 'checked.json'
    c = load(f)
    d = arch_home(m, s, c['job'])
    z = load(d / 'sealed.json')
    assert sha(d / 'sealed.json') == c['sealed'] and c['verified'] != c['job']
    assert sha(d / 'arch_logp.npy') == c['arch_sha'] and sha(d / 'blank_logp.npy') == c['blank_sha']
    return (np.load(d / 'arch_logp.npy', allow_pickle=False).astype(np.float64),
            np.load(d / 'blank_logp.npy', allow_pickle=False).astype(np.float64),
            sha(f))


def run_selftrain(m, branch, part):
    import torch
    from schoollm import loadweights
    timer = time.monotonic()
    j = os.environ['SLURM_JOB_ID']
    arms = st_subsets(m)[part]
    sig = st_pins(m, branch)
    d = st_home(m, branch, part, j)
    d.mkdir(parents=True, exist_ok=False)
    code = panel.snapshot(d, sig)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a = src.menus.config(m, '0', arms[0])
    r = t.actor(m, d, a.seed, a.lr)
    tr = panel.FixedSize(r.tok)
    seq, tails, groups, meta = st_inputs(tr, m)
    tr.check()
    states = {v: st_adapter(m, branch, v) for v in arms}
    raw = []
    checks = {}
    for v in arms:
        obj = states[v]
        p = ROOT / obj['file']
        assert obj['seed'] == a.seed and sha(p) == obj['adapter']
        loadweights(r, p)
        r.net.eval()
        with torch.inference_mode():
            layout = trie.program(tails, meta['edges'])
            checks[v] = trie.test(r, seq, tails, meta, layout)
            scores = torch.full((len(seq), 50), float('nan'), device='cuda', dtype=torch.float32)
            for i, b in enumerate(groups):
                scores[b] = trie.compute(r, [seq[k] for k in b], layout, not i)
                if i and i % 150 == 0:
                    print('st_step', m, branch, part, v, i, len(groups), round(time.monotonic() - timer, 2), flush=True)
            z = scores.cpu().numpy()
            raw.append(z)
            print('st_read', m, branch, part, v, inspect_block(z[None], [v], 2252), round(time.monotonic() - timer, 2), flush=True)
    x = np.stack(raw)
    end_arr = x[:, :1840, :].reshape(len(arms), 460, 4, 50)
    arch_arr = x[:, 1840:2240, :].reshape(len(arms), 100, 4, 50)
    blank_arr = x[:, 2240:, :].reshape(len(arms), 3, 4, 50)
    stats = inspect_block(x, arms, 2252)
    np.save(d / 'end_logp.npy', end_arr, allow_pickle=False)
    np.save(d / 'arch_logp.npy', arch_arr, allow_pickle=False)
    np.save(d / 'blank_logp.npy', blank_arr, allow_pickle=False)
    assert sig == st_pins(m, branch)
    print('sealed', put(d / 'sealed.json', dict(
        mode='selftrain', model=m, branch=branch, part=part, job=j, sig=sig, code=code,
        env=sha(d / 'environment.json'), metadata=hx(meta), refs=states, checks=checks, stats=stats,
        end_sha=sha(d / 'end_logp.npy'), arch_sha=sha(d / 'arch_logp.npy'), blank_sha=sha(d / 'blank_logp.npy'),
        elapsed=time.monotonic() - timer, peak=torch.cuda.max_memory_allocated()
    )), flush=True)


def verify_selftrain(m, branch, part, j):
    arms = st_subsets(m)[part]
    d = st_home(m, branch, part, j)
    z = load(d / 'sealed.json')
    assert (z['mode'], z['model'], z['branch'], z['part'], z['job']) == ('selftrain', m, branch, part, j)
    assert st_pins(m, branch) == z['sig']
    assert z['code'] == sha(d / 'source.tar.gz') and z['env'] == sha(d / 'environment.json')
    assert z['end_sha'] == sha(d / 'end_logp.npy') and z['arch_sha'] == sha(d / 'arch_logp.npy') and z['blank_sha'] == sha(d / 'blank_logp.npy')
    env = load(d / 'environment.json')
    assert env['model'] == load(ROOT / 'env' / (m + '.json')) and env['rank'] == 8 and env['target'] == 'full'
    end_arr = np.load(d / 'end_logp.npy', allow_pickle=False)
    arch_arr = np.load(d / 'arch_logp.npy', allow_pickle=False)
    blank_arr = np.load(d / 'blank_logp.npy', allow_pickle=False)
    assert end_arr.shape == (len(arms), 460, 4, 50) and arch_arr.shape == (len(arms), 100, 4, 50) and blank_arr.shape == (len(arms), 3, 4, 50)
    x = np.concatenate([end_arr.reshape(len(arms), 1840, 50), arch_arr.reshape(len(arms), 400, 50), blank_arr.reshape(len(arms), 12, 50)], axis=1)
    assert inspect_block(x, arms, 2252) == z['stats']
    tr = panel.FixedSize(t.tokenizer(m))
    _, _, _, meta = st_inputs(tr, m)
    tr.check()
    assert z['metadata'] == hx(meta)
    for v, row in zip(arms, x, strict=True):
        assert st_adapter(m, branch, v) == z['refs'][v]
        for c, r in zip(('direct', 'reversed'), z['checks'][v], strict=True):
            assert r['test'] == c and r['checked'] == 200 and r['mean'] < 0.1 and r['maximum'] < 0.65
        ind = [math.fsum(math.exp(float(p)) for p in q) for q in row]
        assert min(ind) > 0 and max(ind) <= 1.0001
        assert abs(math.fsum(ind) / len(row) - z['stats'][v]['mean']) < 1e-10
    dest = st_dest(m, branch, part)
    dest.mkdir(parents=True, exist_ok=False)
    print('verified', put(dest / 'checked.json', dict(
        job=j, verified=os.environ['SLURM_JOB_ID'], sealed=sha(d / 'sealed.json'),
        end_sha=z['end_sha'], arch_sha=z['arch_sha'], blank_sha=z['blank_sha']
    )), flush=True)


def access_selftrain(m, branch):
    parts = list(st_subsets(m))
    ends, archs, blanks, keys, arms = [], [], [], {}, []
    for part in parts:
        f = st_dest(m, branch, part) / 'checked.json'
        c = load(f)
        d = st_home(m, branch, part, c['job'])
        z = load(d / 'sealed.json')
        assert sha(d / 'sealed.json') == c['sealed'] and c['verified'] != c['job']
        assert sha(d / 'end_logp.npy') == c['end_sha'] and sha(d / 'arch_logp.npy') == c['arch_sha'] and sha(d / 'blank_logp.npy') == c['blank_sha']
        ends.append(np.load(d / 'end_logp.npy', allow_pickle=False).astype(np.float64))
        archs.append(np.load(d / 'arch_logp.npy', allow_pickle=False).astype(np.float64))
        blanks.append(np.load(d / 'blank_logp.npy', allow_pickle=False).astype(np.float64))
        keys[part] = sha(f)
        arms.extend(st_subsets(m)[part])
    assert tuple(arms) == tuple(ARMS)
    return np.concatenate(ends, axis=0), np.concatenate(archs, axis=0), np.concatenate(blanks, axis=0), keys


def preflight():
    import calibrate916 as cal916
    cal916.test()
    for m in ('olmo7', 'olmo1'):
        tr = panel.FixedSize(t.tokenizer(m))
        for s in ('A', 'O'):
            _ = arch_pins(m, s)
            seq, tails, groups, meta = arch_inputs(tr, m, s)
            print('preflight_arch_ok', m, s, len(seq), len(groups), meta['fee']['calls'], flush=True)
        for branch in ('0', 'T2', 'U2'):
            _ = st_pins(m, branch)
            for v in ARMS:
                _ = st_adapter(m, branch, v)
        seq, tails, groups, meta = st_inputs(tr, m)
        tr.check()
        print('preflight_st_ok', m, len(seq), len(groups), meta['fee']['calls'], flush=True)
    import decode916  # verify clean import
    print('ALL 916 PREFLIGHT & PLANTED TESTS PASSED', flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    cmd = sys.argv[1]
    {
        'preflight': preflight,
        'archive': run_archive,
        'verify_archive': verify_archive,
        'selftrain': run_selftrain,
        'verify_selftrain': verify_selftrain,
    }[cmd](*sys.argv[2:])
