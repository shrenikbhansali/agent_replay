"""Describe openings and paired outcomes for the matched-opening intervention."""
import sqlite3, sys, json, itertools, collections
from pathlib import Path
import compare1154 as cp
import mix1160 as mix
import opening1164 as late
from trace499 import ROOT,sha,hx,put


def report():
    ids = {'hide':'7902625', 'latehide':'7903237', 'mix':'7902562',
           'lateshow':'7903239', 'show':'7902627'}
    summary, traces, fits = {}, {}, {}
    for name, job in ids.items():
        x, rows, dev = cp.student(job)
        assert x['args'] == ['o37', '115401', name, 'none', '120']
        assert len(rows) == 120
        train = x['training']
        fn = late.choose if name.startswith('late') else mix.choose
        mask, counts = fn(115401, name)
        assert train['assignment'] == hx(mask) and train['counts'] == counts
        assert counts['cue'] == 888
        fits[name] = (train['labels'], train['stats']['out'], dev)
        traces[name] = rows
        first = [r['steps'][0] for r in rows]
        cmds = collections.Counter(t['cmd'] for t in first)
        bytype = collections.Counter(r['family'] for r in rows)
        wins = collections.Counter(r['family'] for r in rows if r['win'])
        summary[name] = dict(n=len(rows), wins=sum(wins.values()), family_n=bytype,
            family_wins={f:wins[f] for f in bytype}, counts=counts, distinct_first=len(cmds),
            illegal_first=sum(not t['legal'] for t in first),
            travel_first=sum(t['cmd'].startswith('go to ') for t in first),
            check=sha(cp.s.OUT/job/'checked.json'))
    assert len(set(fits.values())) == 1
    agreements = {}
    for a,b in itertools.combinations(ids,2):
        stats = cp.analyze(traces[b],traces[a])
        def first(r): return r['steps'][0]
        pairs = list(zip(traces[a],traces[b],strict=True))
        assert all(first(l)['prompt']==first(r)['prompt'] and
                   first(l)['before']==first(r)['before'] for l,r in pairs)
        agree = [(l,r) for l,r in pairs if first(l)['cmd']==first(r)['cmd']]
        agreements[f'{a}_minus_{b}'] = dict(first_equal=len(agree),
            wins_if_equal=[sum(l['win'] for l,r in agree),sum(r['win'] for l,r in agree)],
            paired=stats)
    return dict(ids=ids,by_arm=summary,comparisons=agreements,code=sha(Path(__file__)),
                analysis=sha(Path(cp.__file__)))


if __name__=='__main__':
    out = report()
    if len(sys.argv)>1:
        assert sys.argv[1].isalnum()
        put(ROOT/'results/program/1160'/('opening_'+sys.argv[1]+'.json'),out)
    print(json.dumps(out))
