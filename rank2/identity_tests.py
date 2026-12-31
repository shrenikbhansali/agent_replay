"""Dry run for prospective choice, forecast and inference without opening any archive."""
import json
import numpy as np
from rank2.identity_data import Table
from rank2.identity_fit import decision
from rank2.identity_assess import panel,combine,strata,CONTRASTS,POLICY
from rank2.mt_eval import group_weights,top
from rank2.mt_inference import Resampling
from rank2.route_inference import bootstrap_upper

def dry(seed=83029):
    rng=np.random.default_rng(seed)
    data={};train={};selection={}
    for t,count in [('w26',4),('oeg',10),('xlsum',14),('livecodebench',1),('mmlupro',1)]:
        for j in range(count):
            name=t+'/'+str(j)
            T=9+(j%3);J=3+j%2
            def make(side,n):
                s=rng.integers(-2,3,(n,T,J)).astype(float)
                y=rng.integers(0,3,(n,T)).astype(float)/2
                if j==1:
                    s[:,:,1]=s[:,:,0]
                    y[:,0]=1.
                if j==5:y.fill(1.)
                if j==7:s.fill(0.)
                return Table(name,t,sorted(map(str,range(T))),sorted(map(str,range(J))),
                    np.array([side+str(i) for i in range(n)]),
                    np.array([t+side+str(i//2) for i in range(n)]),s,y)
            train[name]=a=make('s',9)
            data[name]=b=make('f',13)
            blind=Table(b.name,t,b.systems,b.judges,b.ids,b.groups,b.scores,None)
            selection[name]=decision(a,blind)
    base=Resampling(data,2048,seed)
    parts={}
    for k,b in data.items():
        a=train[k];q=selection[k]
        z=parts[k]=panel(a,b,q,base)
        # Confirm policy, system and targeting point calculations independently.
        j=q['choices']['Pair'];h=q['system']
        y=b.y*100
        v=group_weights(b.groups)
        p=np.zeros_like(y)
        for i,s in enumerate(b.scores[:,:,j]):
            mx=np.where(s==s.max())[0]
            p[i,mx]=1/len(mx)
        grade=np.sum(v[:,None]*p*y)
        val=v@y[:,h]-grade
        assert abs(z['effects'][1]-val)<1.e-9
        x=sum(np.cov(p[:,i],y[:,i],aweights=v,ddof=0)[0,1] for i in range(y.shape[1]))
        assert abs(x-z['effects'][0])<1.e-9
        for ix in [0,1,166,1999]:
            w=v*base.exp[ix,np.searchsorted(base.groups,b.groups)]
            w/=w.sum()
            grade=np.sum(w[:,None]*p*y)
            assert abs(z['boot'][ix,1]-(w@y[:,h]-grade))<1.e-9
            assert abs(z['boot'][ix,0]-(grade-(w@y)@(w@p)))<1.e-9
        assert abs(z['effects'][1]+z['effects'][3]-z['effects'][2])<1.e-9
    wt=strata(parts)
    r={k:combine(parts,amount) for k,amount in wt.items()}
    assert len(json.dumps(r,allow_nan=False))>0
    for m in CONTRASTS:
        macro=r['main']['effects'][m]['estimate']
        ref=np.mean([r[src]['effects'][m]['estimate'] for src in ('w26','mist','rbench')])
        assert abs(macro-ref)<1.e-9
    print('PASS',len(parts),len(POLICY),len(CONTRASTS),seed)
if __name__=='__main__':dry()
