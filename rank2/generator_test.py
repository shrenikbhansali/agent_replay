"""Score hidden budgets and the prespecified table comparisons on fixed panels."""
from pathlib import Path
from fractions import Fraction as Q
import sys,json,os,gzip
import numpy as np
from rank2.generator_lock import TABLES,LOCK,PROOF,check
from rank2.generator_stage import disclose,panel,POWERS,BASE,masks
from rank2.generator_plan import ROOT,sha,AIMS,forecast,TASKS
from rank2.reader import decisions,interval,verify
from rank2.trajectory import exact
from rank2.decision import save

COLUMNS=dict(powers=POWERS,exchange=[2,5,10,20,30],prefix=list(range(2,7)),uniform=[2,10,17,24,32],
    ten=[2,3,4,6,9,13,18,24,29,32],early10=list(range(2,12)),full=list(range(2,33)))

def source():
    base=json.loads(TABLES.read_text())
    assert sha(AIMS)==base['plan'] and json.loads(AIMS.read_text())==forecast()
    assert base['code']==sha(ROOT/'rank2/generator_stage.py')
    r=check(full=False)
    assert sha(LOCK)==sha(ROOT/f".bench/rank2/{r['job']}/{LOCK.name}")
    return base,r

def read(name,base):
    path=BASE/base['job']
    assert base['panels'][name]['meta']==json.loads((path/(name+'.json')).read_text())
    return panel(path,name)

def evaluate(table,cert,num,d):
    y=[[Q(int(a),int(b)) for a,b in zip(row[1:],d[1:])] for row in num]
    j=len(y)
    n=table['n']
    scores=decisions(table,cert)
    intervals=verify(table,cert)
    best=list(map(max,zip(*y)))
    picks=[a['choice'] for a in scores['chosen']]
    def regret(ids):
        v=[b-y[p][k] for k,(p,b) in enumerate(zip(ids,best,strict=True))]
        return dict(gap=list(map(float,v)),max=float(max(v)),mean=float(sum(v)/len(v)),hits=v.count(0))
    def deviation(est):
        z=np.abs(np.array(est)-np.array(y,float))
        return dict(max=z.max(),mean=z.mean())
    def fn(name):
        op=scores[name]
        return dict(loss=regret(op['choices']),error=deviation(op['estimates']))
    slack=[]
    for k,entry in enumerate(scores['chosen']):
        for a in range(j):
            l,h=intervals[a][k]
            assert l<=y[a][k]<=h
        loss=best[k]-y[picks[k]][k]
        margin=Q(entry['worst'])-loss
        assert margin>=0
        slack.append(float(margin))
        if entry['strict']:assert all(y[picks[k]][k]>y[b][k] for b in range(j) if b!=picks[k])
    w=[Q(r['worst']) for r in scores['chosen']]
    return dict(counts=scores['counts'],loss=regret(picks),strict=sum(q['strict'] for q in scores['chosen']),
        error=deviation(scores['midpoint']),worst=max(map(float,w)),bound_mean=float(sum(w)/len(w)),
        min_slack=min(slack),bounds=list(map(float,w)),picks=picks,linear=fn('linear'),log=fn('log'),
        common=[dict(index=i,loss=regret([i]*31)) for i in scores['common']],
        two=regret([scores['two']]*31))

def hidden(table,values,num,d):
    # Interior unreported budget losses. Require the common displayed winner,
    # or strict displayed sign for a fixed pair.
    hidden=[k for k in range(3,32) if k not in table['indices']]
    def maximum(a,b=None):
        def delta(k):
            key=k-1
            ref=max(num[:,key]) if b is None else num[b,key]
            return Q(int(ref-num[a,key]),int(d[key]))
        z,k=max([(delta(k),-k) for k in hidden])
        return dict(chosen=a,other=b,loss=float(z),worst_k=-k,miss=bool(z>=Q(1,100)))
    leaders=[maximum(a) for a in values['common']]
    pairs=[]
    for pair in values['pairs']:
        a,b=pair['a'],pair['b']
        if min(pair['signs'])>0:pairs.append(maximum(a,b))
        if max(pair['signs'])<0:pairs.append(maximum(b,a))
    return dict(leaders=leaders,pairs=pairs,grid=table['indices'])

def assess(task,base,dec,dyadic,out):
    data=dict(task=task,job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),lock=sha(LOCK),
        tables=sha(TABLES),grids=COLUMNS,panels={})
    for name in [task]+([task+'_source'] if task.startswith('llama') else []):
        x=read(name,base)
        rec={}
        for role,mask in masks(task,x):
            y=x.subset(mask)
            _,p,den,num,d,_=exact(y.y,y.s)
            values=dict(n=len(y.y),models=y.models,fingerprint=y.fingerprint(),
                x=[[str(v) for v in row] for row in p],den=str(den),accuracy=(num/d).astype(float).tolist(),designs={})
            # Full comparisons on all original roles and primary assessment panels.
            choices=list(COLUMNS)
            if (role in ['first','second','pilot','selection']):choices=['powers','exchange']
            for kind in choices:
                table=disclose(y,COLUMNS[kind])
                if kind=='powers':
                    assert table==base['panels'][name]['tables'][role]
                    proof=dyadic[name][role]
                    v=decisions(table,proof)
                    assert v==dec['decisions'][name][role]
                    values['interior']=hidden(table,v,num,d)
                else:
                    proof=interval(table)
                res=evaluate(table,proof,num,d)
                if kind=='ten':assert res['worst']<.0004448
                if kind=='full':assert res['worst']<=.000100000001
                values['designs'][kind]=res
                fn=f'{name}_{role}_{kind}.json.gz'
                (out/fn).write_bytes(gzip.compress(json.dumps(dict(table=table,proof=proof),
                    separators=(',',':'),sort_keys=True).encode(),mtime=0))
                res['proof']=sha(out/fn)
            rec[role]=values
            print(name,role,'counts',[(d,q['counts']['1/1000']) for d,q in values['designs'].items()],
                 'interior',values['interior']['leaders'],flush=True)
        data['panels'][name]=rec
    save(out/(task+'_certification.json'),data)

if __name__=='__main__':
    base,dec=source()
    proof=json.loads(gzip.decompress(PROOF.read_bytes()))
    out=Path(os.environ['RANK_PRIVATE'])
    for task in sys.argv[1:]:
        assert task in TASKS
        assess(task,base,dec,proof,out)
