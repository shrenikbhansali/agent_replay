"""Rebuild exact subset means from released counts and cross-check transfer output."""
from math import comb,isclose
from pathlib import Path
from itertools import combinations
from fractions import Fraction as Q
import json,sys
from rank2.source_transfer import sha,ROOT,TASKS,source,predict,seed

def check(task,x,pilot):
    assert x['task']==task and source(task)==x['source'] and x['seed']==seed(task)+(0 if pilot else 20000)
    for source_key,part in [('input','pilot' if pilot else 'selection'),('target','pilot' if pilot else 'deployment')]:
        meta=json.loads((ROOT/f'rank2/evidence/measurement/{task}_{part}.json').read_text())
        for key in 'models n t j repeats strata'.split():assert x[source_key][key]==meta[key]
    c=x['curve']
    n,t,j=[c[k] for k in ('n','t','j')]
    assert c['models']==x['input']['models']==x['target']['models']
    assert x['banks']%8==0 and x['bank_perms']==128
    assert c['models']==predict()['sources'][source(task)]['models']
    w=c['utility']
    rows=[[int(z) for z in r] for r in c['exact_num']]
    scale=int(c['exact_den'])
    assert len(rows)==j and all(len(r)==t for r in rows)
    assert len({sum(r) for r in rows})==1
    assert all(0<=v<=scale for r in rows for v in r)
    def close(a,b):assert isclose(a,b,rel_tol=0.,abs_tol=1e-12),(a,b)
    exact=[]
    for k in range(1,t+1):
        z=[sum(v*comb(t-1-i,k-1) for i,v in enumerate(row)) for row in rows]
        assert [i for i,v in enumerate(z) if v==max(z)]==c['leaders'][k-1]
        for r,v in enumerate(z):close(v/(scale*comb(t,k)),w[r][k-1])
        exact.append(z)
    for pair,(a,b) in zip(c['pairs'],combinations(range(j),2),strict=True):
        assert [pair['i'],pair['j']]==[a,b]
        sig=[(k+1,r[a]-r[b]) for k,r in enumerate(exact) if r[a]!=r[b]]
        assert pair['edges']==[[k,h] for (k,i),(h,v) in zip(sig,sig[1:]) if i*v<0]
        sec=[sum((k-h+1)*(rows[a][h]-rows[b][h]) for h in range(k+1)) for k in range(t)]
        assert pair['twice_dominance']==(max(sec)<=0 or min(sec)>=0)
    assert len(x['results'])==3
    for b in ('96','48','192'):
        group=x['results'][b]
        count=group['trials']
        assert count==x['banks']*(2048 if pilot else 4096 if b=='96' else 1024)
        methods=group['methods']
        assert len(methods)==17
        for m,row in methods.items():
            f=row['freq']
            close(sum(f),1.)
            assert len(f)==j and all(v>=0 and abs(v*count-round(v*count))<1e-9 for v in f)
            assert 0<=row['spent']<=j*int(b)
            close(row['switch'],1-sum(v*v for v in f))
            for k,y in enumerate(row['curve']):close(y,sum(p*z[k] for p,z in zip(f,w)))
            close(row['utility'],row['curve'][7])
            close(row['regret'],max(r[7] for r in w)-row['utility'])
        close(group['primary']['gain'],methods['mixedSH']['utility']-methods['halvepair']['utility'])
    z=x['results']['96']
    if not pilot:assert z['primary']['mcse']<=.0005
    print(task,n,c['counts'],'F2 loss',round(c['f2_maximum_loss']*100,4),
         '96 gain / SE / room',*[round(100*v,5) for v in [z['primary']['gain'],z['primary']['mcse'],z['methods']['halvepair']['regret']]])

def verify(job,mode):
    base=ROOT/'.bench/rank2'
    p=base/job
    log,=(base/'logs').glob(f'*-{job}.log')
    assert f'COMPLETE {job}' in log.read_text()
    name='rank2_transfer_pilot.json'
    assert mode in ('pilot','main')
    for task in TASKS:
        path=p/(name if mode=='pilot' else f'{task}_transfer.json')
        data=json.loads(path.read_text())
        assert data['job']==job and data['code']==sha(ROOT/'rank2/transfer.py')
        if mode=='pilot':
            assert data['source_sha256']==sha(ROOT/'prereg/rank2_transfer_source.json')
            data=data['targets'][task]
        else:
            assert data['lock']==sha(ROOT/'prereg'/name)
        check(task,data,mode=='pilot')
if __name__=='__main__':verify(*sys.argv[1:])
