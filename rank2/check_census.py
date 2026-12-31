"""Verify exact integer directions, release claims, transfers and aggregate counts."""
import json,os,sys
from pathlib import Path
from itertools import combinations
from math import comb,isclose
from rank2.source_transfer import sha,ROOT

def verify(q):
    assert q['draws']==4096 and q['code']==sha(ROOT/'rank2/census.py') and q['field_program']==sha(ROOT/'rank2/census_field.py')
    n,t,j=(q[k] for k in ['n','t','j'])
    assert sum(q['class_counts'])==n and q['mixtures']==n-q['class_counts'][0]-q['class_counts'][-1]
    rows=[[int(v) for v in r] for r in q['exact_num']]
    assert len(rows)==j and len(q['models'])==j
    den=int(q['exact_den'])
    assert all(sum(r)*n==den*sum(i*c for i,c in enumerate(q['class_counts'])) for r in rows)
    raw=[]
    for k in range(1,t+1):
        z=[sum(comb(t-1-i,k-1)*a for i,a in enumerate(r)) for r in rows]
        raw.append(z)
        assert all(q['utility'][i][k-1]==a/(den*comb(t,k)) for i,a in enumerate(z))
        assert q['leaders'][k-1]==[a for a,v in enumerate(z) if v==max(z)]
    for s,(a,b) in zip(q['pairs'],combinations(range(j),2),strict=True):
        assert s['i']==a and s['j']==b
        diff=[(k+1,z[a]-z[b]) for k,z in enumerate(raw) if z[a]!=z[b]]
        assert s['edges']==[[k,l] for (k,m),(l,v) in zip(diff,diff[1:]) if m*v<0]
        assert (not s['twice_dominance']) or not s['edges']
    for kind in ['pair_loss','auc_loss']+(['released_loss'] if q['name'].startswith('ppe_') else []):
        c=q[kind]
        ids=c['indices']
        for k,(a,r) in enumerate(zip(c['gap'],raw,strict=True)):
            assert isclose(a,(max(r)-sum(r[i] for i in ids)/len(ids))/(den*comb(t,k+1)),abs_tol=1e-12)
        assert c['worst']==max(c['gap'])
    if q['name'].startswith('ppe_'):
        info=q['source']
        assert sum(info['exposed_slots_hist'].values())==n and not info['equal_exposure']
    if q['name'] in ('h7','h6','llama_math','llama_gsm'):
        a=json.loads((ROOT/f"rank2/evidence/generators/{q['name']}_curves.json").read_text())
        b=a['roles']['all' if q['name'].startswith('h') else 'deployment']
        assert b['utility']==q['utility'] and b['auc']==q['auc']
    return q

def read(src):
    return {v['name']:v for p in src.glob('*_census.json') if (v:=verify(json.loads(p.read_text())))}

if __name__=='__main__':
    import shutil
    src=ROOT/'.bench/rank2'/sys.argv[1]
    out=ROOT/'rank2/evidence/census'
    r=read(src)
    assert len(r)==16
    out.mkdir(exist_ok=True)
    for key,v in r.items():
        assert v['job']==src.name
        p=src/(key+'_census.json')
        shutil.copyfile(p,out/p.name)
    for group in [list(k for k in r if k.startswith('ppe_')),list(r)]:
        rows=[r[k] for k in group]
        print(len(group),'n / models / pairs / crossed / large / certified / sample robust / auc reversals / auc robust')
        pairs=[(s,z['bands']['fband'][0],z['bands']['both'][0]) for z in rows for s in z['pairs']]
        print(sum(z['n'] for z in rows),len(set(m for z in rows for m in z['models'])),len(pairs),
          sum(bool(s['edges']) for s,b,c in pairs),sum(s['weakest_reversal']>=.01 for s,b,c in pairs),
          sum(s['twice_dominance'] for s,b,c in pairs),sum(s['weakest_reversal']>b for s,b,c in pairs),
          sum(s['auc_vs_curve'] for s,b,c in pairs),sum(s['auc_reverse_strength']>c for s,b,c in pairs))
        print('common/hidden',sum(bool(z['power_leaders']) for z in rows),sum(any(a>=.01 for a in z['grid_misses']) for z in rows))
        print('loss>.01',[(z['name'],round(100*z['pair_loss']['worst'],2),round(100*z['auc_loss']['worst'],2)) for z in rows if max(z['pair_loss']['worst'],z['auc_loss']['worst'])>=.01])
