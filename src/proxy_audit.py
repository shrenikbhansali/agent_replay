"""Summarize immutable paired traces, including error dispersion and cost."""
import csv
import gzip
import json
import itertools
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT.parent / 'autoresearch'
RUN = AUTO / 'runs/dev/both'
FROZEN = AUTO / 'evidence/reference/dev/both'
OUT = ROOT / 'results'
SEEDS = [11, 23, 47]
TASKS = ['audit','pending','fresh','safe','far','veto','replay','restore']


def dump(data, name):
    with (OUT / name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def rows(run, arm, depth):
    for seed in SEEDS:
        path = run / 'traces' / f'a-{seed}-{arm}-{depth}.json.gz'
        with gzip.open(path, 'rt') as f:
            for row in json.load(f):
                yield (seed, row['id']), row


def main():
    OUT.mkdir(exist_ok=True)
    costs, metrics, counts, overlap, detail, effects = [], [], [], [], [], []
    for path in [AUTO/'runs/smoke/both/001'] + [RUN / f'{i:03d}' for i in range(1, 5)]:
        rec = json.loads((path / 'record.json').read_text())
        assert rec['status'] == 'ok'
        costs.append(dict(source=str(path.relative_to(AUTO)), seconds=rec['seconds'],
                          version=rec['numpy'], sha256=rec['candidate'], status=rec['status']))
        if rec['mode'] == 'smoke':
            continue
        if int(path.name) <= 3:
            def summary(p):
                return json.loads((p / 'summary.json').read_text())
            def compare(a,b):
                if isinstance(a,dict):
                    assert a.keys()==b.keys()
                    return max(compare(a[k],b[k]) for k in a)
                if isinstance(a,list):
                    assert len(a)==len(b)
                    return max(compare(x,y) for x,y in zip(a,b))
                if isinstance(a,(int,float)):
                    return abs(a-b)
                assert a==b
                return 0
            err = compare(summary(path),summary(FROZEN/path.name))
            assert err < 1e-8, err
            print('Max discrepancy vs bundled summary', path.name,err)
        for arm in ['shared_natural','query_natural','query_mixed','query_paired','shared_paired','shared_mixed']:
            for depth in [0,12,48,144]:
                if path.name!='001' and (arm not in ['query_paired','query_mixed'] or depth!=144):
                    continue
                rr = dict(rows(path,arm,depth))
                pre = [v['hit'][0] for v in rr.values()]
                post = [v['hit'][1] for v in rr.values()]
                err = [[TASKS[i] for i,e in enumerate(r) if not e] for r in post]
                meta = dict(run=path.name,arm=arm,depth=depth)
                if path.name!='001' and arm=='query_mixed':
                    assert rr==dict(rows(RUN/'001',arm,depth))
                for key, r in rr.items():
                    detail.append(dict(**meta,seed=key[0],workflow=key[1],direction=r['direction'],
                                       stable=''.join(map(str,r['hit'][0])),edited=''.join(map(str,r['hit'][1])),
                                       wrong='|'.join(t for t,h in zip(TASKS,r['hit'][1]) if not h)))
                for subset in ('all','tighten','relax'):
                    inds=[i for i,v in enumerate(rr.values()) if v['direction']==subset or subset=='all']
                    n=len(inds)
                    c=Counter(len(err[i]) for i in inds)
                    wrong=sum(len(err[i]) for i in inds)
                    dispersed=n-c[0]
                    m=dict(**meta,direction=subset,n=n,stable=mean(sum(pre[i])/8 for i in inds),
                           edited=1-wrong/(8*n),joint=c[0]/n,wrong=wrong,failed=dispersed,
                           extra_errors=wrong-dispersed,
                           **{'n'+str(j):c[j] for j in range(9)},
                           **{t:sum(t in err[i] for i in inds) for t in TASKS})
                    counts.append(m)
                    if (subset=='all' and depth in (0,144) and arm in ('shared_natural','query_paired')):
                        print(path.name,arm,depth, 'errors,failed,extra:',wrong,dispersed,wrong-dispersed,
                              'hist',dict(c), 'per role:', {t:m[t] for t in TASKS})
                for a,b in itertools.combinations(TASKS,2):
                    overlap.append(dict(**meta,first=a,second=b,both=sum(a in e and b in e for e in err)))
        for v in json.loads((path / 'metrics.json').read_text())['A']['rows']:
            if v['depth']==144:
                metrics.append(dict(run=path.name,**v))
    for new,old in [('004','001'),('004','002')]:
        x,y=(dict(rows(RUN/k,'query_paired',144)) for k in (new,old))
        for key in x:
            assert x[key]['gold']==y[key]['gold']
            if x[key]['hit']!=y[key]['hit']:
                diff=dict(new=new,ref=old,seed=key[0],workflow=key[1],direction=x[key]['direction'],
                          before=y[key]['hit'],after=x[key]['hit'])
                effects.append(diff)
                print(diff)
    dump(effects,'proxy_disagreements.csv')
    dump(detail,'proxy_paired.csv')
    dump(metrics,'proxy_seeds.csv')
    dump(counts,'proxy_histogram.csv')
    dump(overlap,'proxy_overlap.csv')
    dump(costs,'proxy_costs.csv')


if __name__=='__main__':
    main()
