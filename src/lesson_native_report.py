"""Replay and validate every 236 native command against the original policy."""
from lesson_native import Agent,ghash
from skill_search import DST,sha,load,rooms,interact,rank,dumpcsv,visible
from collections import Counter
import numpy as np,json,sys
HERE=DST/'native'
def recompute(text,z,seed,record):
    steps=iter(record['log'])
    def get(a):
        cmd,msg,won=next(steps)
        assert a==cmd,(a,cmd)
        return msg,won
    status=Agent(text,get,z,seed,50).solve()
    assert next(steps,None)is None
    assert all(status[k]==record[k]for k in status)
    assert status['win']==bool(record['log'][-1][2])
    return status
BUDGETS=(5,10,15,20,30,50)
def summary(data,m,stem='full'):
    keys=['win'+str(v)for v in BUDGETS]+['cost','first5']
    out=[];paired=[];by={}
    for t in ['any','two','light','put','heat','clean','cool']:
        rows=[r for r in data if t=='any'or r['family']==t]
        if not rows:continue
        scenes=sorted(set(r['scene']for r in rows))
        arms=list(dict.fromkeys(r['arm']for r in rows))
        for a in arms:
            r=[x for x in rows if x['arm']==a]
            counts=Counter(x['scene']for x in r)
            x=np.array([[q[k]for k in keys]for q in r],float)
            sc=np.stack([np.mean(x[[i for i,v in enumerate(r)if v['scene']==b]],axis=0)for b in scenes])
            if t=='any':
                by[a]=sc
                print(a,len(x),len(sc),' '.join(f'{z:.4f}'for z in sc.mean(0)),Counter(q['result']for q in r))
            for style,v in [('scene',sc),('game',x)]:
                out.append(dict(family=t,arm=a,style=style,n=len(v),**dict(zip(keys,v.mean(0)))))
    n=len(next(iter(by.values())))
    w=np.random.default_rng(236).multinomial(n,np.full(n,1./n),size=10000)
    for a,x in by.items():
        for b,y in by.items():
            if a==b:continue
            delta=x-y
            ci=np.quantile(w@delta/n,[.025,.975],axis=0)
            for j,k in enumerate(keys):
                paired.append(dict(arm=a,ref=b,metric=k,n=n,mean=delta[:,j].mean(),lo=ci[0,j],hi=ci[1,j]))
    for label,x in [('games',data),('summary',out),('paired',paired)]:
        dumpcsv(HERE/f'{stem}_{m}_{label}.csv',x)
def run(m,count=12):
    spec=load(HERE/f'cohort_{m}.json')
    path=HERE/f'model_{m}.npz'
    assert sha(path)==spec['score']
    matrix=dict(np.load(path))
    roster={r['index']:r for r in spec['cohort']}
    sim=rooms()
    data=[]
    seen=set()
    checks=issued=0
    for j in range(count):
        f,=HERE.glob(f'full_{m}_{j}of{count}_*.jsonl')
        h=load(f.with_suffix('.json'))
        assert sha(f)==h['data']and not h['errors']and h['score']==spec['score']
        for line in f.open():
            row=json.loads(line)
            i=row['index']
            assert i not in seen
            seen.add(i)
            assert all(row[k]==v for k,v in roster[i].items())
            assert row['text']==ghash(row['initial']) and sim[i].task.initial==row['initial']
            s=row['seed']
            assert list(row['status'])==spec['policy']
            for a,status in row['status'].items():
                z=matrix[f'{s}_{a}']
                r=recompute(row['initial'],z,s,status)
                ep=sim[i].run(rank(sim[i].task,z,s))
                hit=r['first']and r['first']['n']<=5
                assert bool(hit)==ep.success,(i,a,hit,ep.success)
                if hit:assert r['first']['index']==ep.trace[-1].index
                checks+=1
                issued+=r['commands']
                cost=r['commands']if r['win']else 51
                data.append(dict(scene=row['scene'],index=i,arm=a,seed=s,family=r['type'],result=r['result'],
                    commands=r['commands'],cost=cost,first5=int(bool(hit)),**{'win'+str(k):int(cost<=k) for k in BUDGETS}))
    assert seen==set(roster)
    print('verified',len(seen),len(data),checks,'native commands',issued)
    summary(data,m)
if __name__=='__main__':run(sys.argv[1])
