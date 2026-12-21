"""Counterfactual shuffles for pipeline testing. No hidden logs, results or actual student outputs."""
from rank448 import *
from board448 import *
import collections,sys
def synthetic(s,k,swap,doexec=False):
    b=load(s,k)
    # Simulate proposals by copying public baseline calls. A fake student can use another ordering.
    inds=[0,1,2,0]if not swap else[2,2,2,1]
    obs=b.t['panel']
    data={h:{u:obs[u]['docs'][i]for u in b.ids}for h,i in zip('DGHM',inds)}
    raw=dict(data=data,fp={h:{u:b.t['fp'][u][i]for u in b.ids}for h,i in zip('DGHM',inds)},
        meta={h:{u:obs[u]['meta'][i]for u in b.ids}for h,i in zip('DGHM',inds)})
    if doexec:
        ev=local(b,data)
        assert all(ev[h]==raw[h]for h in ('data','fp','meta'))
        print('executed',s,ev['calls'],flush=True)
    a=opts(s,'D'if swap else'F',k)
    r=dict(body=raw,policies=policies(a,b,raw));first=features(b.e,b.ids,b.t['panel'])
    for c in 'MH':
        other,_=panel(b,r['body'],c)
        for p in 'SV':
            ty,z=choose(b,r,c,p)
            twice=[u for i,u in enumerate(b.U)if i%6==3 and u not in b.A and z[u]is not None]
            gr=learn(b,r,c,p,first,other,twice)
            assert gr['order']==fixed(gr['margin'])
            if not swap and c+p=='HV':assert not gr['n']
            print('fake',s,swap,c,p,gr['n'],gr['a'],gr['b'],len(gr['margin']),len(gr['tests']),flush=True)
if __name__=='__main__':
    for s in SIZES:
        synthetic(s,SEEDS[0],False,True);synthetic(s,SEEDS[0],True)
