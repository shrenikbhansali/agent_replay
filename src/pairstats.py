"""337. One history, eight agents. Grade after validation only. Decompose rewards and action interactions."""
from graphslate import load,OUT,ROOT,read,sha,AREACODES
from graph_engine import boards,references
from graphonestats import world
from structstats import score
from factor307 import write
from shop_summary import boot
from collections import Counter
import sys,numpy as np,itertools
def columns(c):
    f={'0':c['000']}
    f.update(w=c['100']-f['0'],r=c['010']-f['0'],m=c['001']-f['0'])
    f.update(wr=c['110']-f['0']-f['w']-f['r'],wm=c['101']-f['0']-f['w']-f['m'],rm=c['011']-f['0']-f['r']-f['m'])
    f['wrm']=c['111']-sum(f.values())
    joint=c['111']-c['000']
    transfer={j:sum(v/len(k)for k,v in f.items()if j in k)for j in 'wrm'}
    assert np.allclose(sum(transfer.values()),joint)
    return {**f,'gain':joint,'mixed':joint-f['w']-f['r']-f['m'],**{'shapley_'+k:v for k,v in transfer.items()}}
def actid(p):
    return tuple(p[0]),tuple(map(tuple,p[1]))
def different(menu):
    keys=list(menu)
    vals={k:actid(menu[k])for k in keys}
    # Equality of complete trajectories for the purpose of task-graph verification.
    answers=list(dict.fromkeys(vals.values()))
    c=columns({k:np.eye(len(answers))[answers.index(a)]for k,a in vals.items()})
    n=0
    for j in range(len(answers)):
        n+=int(any(c[s][j]!=0. for s in ('wr','wm','rm','wrm')))
    return [len(answers),n,int(n>0),int(vals['000']!=vals['111'])]
def verified(m,a,tag):
    d,=[t for t in (ROOT/'runs').glob(f'pairs337_{m}_{a}_{tag}_*')if(t/'verified.json').exists()]
    v=read(d/'verified.json');meta=read(d/'complete.json')
    assert v['src']==sha(d/'complete.json')and v['code']==sha(ROOT/'src'/'paircheck.py')
    choices={}
    for k,p in v['sets'].items():
        f=d/(k+'_crossed.json')
        assert p==sha(f);choices[k]=read(f)
    return choices,meta
def run(m,a,tag):
    data,h=verified(m,a,tag)
    z,T=load(m,a)
    y,g,n=world(z,'dev')
    area=AREACODES[a];ref=references(area,'dev',boards(area,'dev'))
    vals={};swaps={};cases=[];effects={}
    for row,menu in data.items():
        c={}
        for cell,pol in menu.items():
            v,u,t=score(ref,pol);c[cell]=v
            cases.append(dict(m=m,a=a,row=row,cell=cell,accuracy=v.mean(),nodes=u.mean(),edges=t.mean(),
                out=int(v[y.sum(1)==0].sum()),cases=len(v),value=int(v.sum())))
        V=columns(c)
        vals[row]=c
        counts=np.array([different({k:menu[k][u]for k in menu})for u in z['dev']])
        for j,k in enumerate(['distinct','needed','interaction','changed']):V[k]=counts[:,j]
        effects.update({row+'_'+k:x for k,x in V.items()})
        print('row',m,a,row,*[round(100.*V[k].mean(),3)for k in ('0','gain','shapley_w','shapley_r','shapley_m','mixed','interaction')],flush=True)
    for f,l,r in [('orig','hit','full'),('port','porthit','portable')]:
        a0,b=vals[l]['000'],vals[l]['111']
        c,d=vals[r]['000'],vals[r]['111']
        assert set(vals[l])==set(vals[r])
        y=dict(total=d-a0,use=.5*(b-a0+d-c),history=.5*(c-a0+d-b),interaction=d-c-b+a0,
               use_given_hit=b-a0,use_given_bit=d-c,history_if_hit=c-a0,history_if_bit=d-b)
        assert np.allclose(y['total'],y['use']+y['history'])
        effects.update({f+'_'+k:v for k,v in y.items()})
    summary=boot(effects,g)
    for record in summary:
        if record['contrast'].split('_')[0]in ('orig','port')and record['contrast'].split('_')[1]in ('total','use','history'):
            print('contrast',m,a,record['contrast'],*[round(100*record[k],3)for k in ('mean','low','high')],flush=True)
    x=[dict(uid=u,group=g[i],**{k:v[i]for k,v in effects.items()})for i,u in enumerate(z['dev'])]
    for k,v in [('effects',summary),('cells',cases),('cases',x)]:
        loc=OUT/f'pairs337_{m}_{a}_{tag}_{k}.csv';assert not loc.exists()
        write(loc,v)
    print('verified',m,a,sum(p['replay']for p in h['cases'].values()),len(cases),len(summary),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

