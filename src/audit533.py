"""Shared item resampling. Same diagnostic identities across both orders and three rehearsal banks."""
import sqlite3
from verify533 import locked,CODES,ORDERS,DRAWS,MODELS,dest,BASE,Path,ROOT,json,put,load,sha,sys,os,statistics
from audit514 import sheet,write
import numpy as np
CONTRASTS={
    'DH-CH':[0,0,-1,1], 'DL-CL':[-1,1,0,0],
    'interaction':[1,-1,-1,1], 'DH-DL':[0,-1,0,1], 'CH-CL':[-1,0,1,0]}
ENDPOINTS=('old','final','immediate','newest','bwt','fwt','alternate','cap','out')
def source(m,o,d):
    root,doc,pred=locked(m,o,d)
    z=load(root/'graded.json')
    assert z['seal']==sha(root/'seal.json')
    assert all(sha(root/n)==s for n,s in z['files'].items())
    items=sheet(root/'items.csv');cost=sheet(root/'cost.csv')
    ix={(x['task'],x['id'],x['policy'],int(x['stage'])):x for x in items}
    assert len(ix)==len(items)==4*1392
    ts=sorted(ORDERS[o]);seq=ORDERS[o]
    keys={t:sorted({x['id']for x in items if x['task']==t})for t in ts}
    assert all(len(v)==24 for v in keys.values())
    total={x['policy']:x for x in sheet(root/'aggregate.csv')}
    alldata=[]
    for v in CODES:
        def matrix(stage,what='score'):
            return np.array([[float(ix[t,k,v,stage(t) if callable(stage)else stage][what])for k in keys[t]]for t in ts])
        old=np.asarray([t!=seq[-1]for t in ts])[:,None]
        after=np.asarray([t!=seq[0]for t in ts])[:,None]
        final=matrix(15)
        now=matrix(lambda t:seq.index(t)+1)
        fwt=matrix(seq.index)-matrix(0)
        strict=matrix(15,'strict')
        alt=np.where(np.array([t in ('task363','task1687','task875')for t in ts])[:,None],strict,final)
        data=dict(old=final*old*15/14,final=final,immediate=now,newest=final*(~old)*15,bwt=(final-now)*old*15/14,
              fwt=fwt*after*15/14,alternate=alt,cap=matrix(15,'cap'),out=matrix(15,'out'))
        for k,a in data.items():
            if k in total[v]:assert abs(float(a.mean())-float(total[v][k]))<1.e-9
        alldata.append([data[k]for k in ENDPOINTS])
    return np.array(alldata),keys,sha(root/'graded.json'),cost
def audit(m):
    assert m in MODELS and CODES==('CL','DL','CH','DH')
    evidence={};arrays=[];ids=None;costs=[]
    for d in DRAWS:
        row=[]
        for o in '78':
            a,keys,sig,c=source(m,o,d)
            assert ids is None or ids==keys
            ids=keys;row.append(a);evidence[d+o]=sig
            for r in c:costs.append(dict(draw=d,order=o,**r))
        arrays.append(row)
    A=np.array(arrays);assert A.shape==(3,2,4,len(ENDPOINTS),15,24)
    result={};per=[];totals=[];effects=[];intervals=[]
    rng=np.random.default_rng(10533)
    W=rng.multinomial(24,np.full(24,1/24),(10000,15)).reshape(10000,-1)/360
    pos={o:ORDERS[o][-1]for o in '78'}
    for d,ds in zip(['1','2','3','average'],[A[0],A[1],A[2],A.mean(0)]):
        for o,L in [('7',ds[0]),('8',ds[1]),('average',ds.mean(0))]:
            base=dict(model=m,draw=d,order=o)
            for i,v in enumerate(CODES):
                totals.append(dict(**base,policy=v,**{k:float(e.mean())for k,e in zip(ENDPOINTS,L[i])}))
            for name,coeff in CONTRASTS.items():
                z=(L*np.asarray(coeff,dtype=float)[:,None,None,None]).sum(0)
                val=dict(zip(ENDPOINTS,z.mean(axis=(1,2))))
                assert abs(val['final']-val['immediate']-14*val['bwt']/15)<1.e-10
                effects.append(dict(**base,contrast=name,**val))
                if o=='average'and d=='average':
                    H=z.reshape(len(z),-1)
                    boot=W@H.T
                    lo,hi=np.quantile(boot,[.025,.975],axis=0)
                    for i,k in enumerate(ENDPOINTS):
                        intervals.append(dict(**base,contrast=name,endpoint=k,mean=val[k],lo=lo[i],hi=hi[i]))
                    # Drop one task and recompute the old-task denominator separately in each order.
                    z0=(ds*np.asarray(coeff)[None,:,None,None,None]).sum(1)
                    for j,t in enumerate(keys):
                        drop=[]
                        for p,order_ in enumerate('78'):
                            idx=[r for r,q in enumerate(keys)if t!=q and q!=pos[order_]]
                            drop.append(float(z0[p,ENDPOINTS.index('final'),idx].mean()))
                        per.append(dict(**base,task=t,contrast=name,old_drop=statistics.mean(drop),
                            **{k:float(y[j].mean())for k,y in zip(ENDPOINTS,z)if k not in ('old','newest','bwt','fwt')}))
                    print(name,*(round(v*100,3)for v in (val['old'],lo[0],hi[0],val['final'],val['immediate'])),flush=True)
    root=BASE/m/'summary';root.mkdir(exist_ok=False,parents=True)
    files={p:write(root/p,table)for p,table in [('cells.csv',totals),('effects.csv',effects),('intervals.csv',intervals),
             ('tasks.csv',per),('costs.csv',costs)]}
    print('done',put(root/'audit.json',dict(pins=evidence,files=files,scripts={str(p.relative_to(ROOT)):sha(p)for p in
            [Path(__file__),ROOT/'src/audit514.py',ROOT/'src/verify533.py']},job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);audit(*sys.argv[1:])

