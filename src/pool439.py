"""Average repeated arrays, verifying equality of all slot marginals before uncertainty calculations."""
from grade439 import (PARS,STEPS,DIFF,labels,GREEDY,SLOTS,parent,HERE,compares,cards)
from repsummary import ROOT,read,readraw,records,sha,write,dump,csvfile,SEEDS
from skills399 import simultaneous
import numpy as np,sys,itertools
def case(s,k,g):
    d=parent(s,k,g)
    b=read(d/'scores.json')
    assert all(sha(d/f)==h for f,h in b['files'].items())
    assert all(sha(ROOT/'src'/(p+'.py'))==h for p,h in b['code'].items())
    uid,tags,A=readraw(d);G=records(d/'groups.csv')
    assert [r['contrast']for r in G]==tags and np.allclose(A.mean(0),[float(r['mean'])for r in G])
    t={f:A[:,i]for i,f in enumerate(tags)}
    V={}
    same,diff,h=labels(g)
    a=cards(same,diff,h)
    for v in 'DM':
        D={}
        def answers(p):return np.stack([t[v+'.'+j]for j in p])
        for p in same+diff+(h,):
            z=answers(p)
            assert np.allclose(z.mean(0),t[p+'_'+v+'_single'])
            assert np.array_equal(z.max(0),t[p+'_'+v+'_union'])
            assert np.array_equal(t[v+'_'+p+'_set'],t[p+'_'+v+'_chosen'])
            assert np.array_equal(z.max(0)-t[p+'_'+v+'_miss'],t[p+'_'+v+'_chosen'])
        D={policy:{f:np.mean([t[p+'_'+v+'_'+f]for p in seq],axis=0)for f in PARS}for policy,seq in a.items()}
        R=np.stack([answers(p)for p in same])
        J=np.stack([answers(p)for p in diff])
        assert np.array_equal(R.mean(0),J.mean(0))
        D['independent']=dict(union=1-np.prod(1-R.mean(0),axis=0))
        for f in ('single','prompt','completion','valid'):
            assert np.allclose(D['shared'][f],D['different'][f])
        V[v]=D
    out=compares(V)
    assert all(np.allclose(t[name],x)for name,x in out.items())
    return uid,out,sha(d/'scores.json')
def run(s):
    d=HERE/f'pooled_{s}';d.mkdir(exist_ok=True)
    assert not (d/'complete.json').exists()
    proof={};data={};ref=None;rows=[];scores=[]
    for g in GREEDY:
        for k in SEEDS:
            uid,y,h=case(s,k,g)
            if ref is None:ref=uid
            assert ref==uid
            proof[g+str(k)]=h
            rows.append(dict(size=s,source=g,seed=k,**{p:float(x.mean())for p,x in y.items()}))
            data[g,k]=y
    X={g+'_'+p:np.mean([data[g,k][p]for k in SEEDS],axis=0)for g in GREEDY for p in y}
    db=np.array([g for u,g in uid])
    out=dump(d,'all',db,np.ones(len(db),bool),X)
    focus=[]
    for g in GREEDY:
        for policy in (*STEPS,*(p+'-'+q for p,q in DIFF)):
            for v in ('D','M','M-D'):
                scores.append(dict(source=g,policy=policy,train=v,**{p:out['_'.join([g,policy,v,p])]['mean']for p in PARS}))
        for v in ('D','M','M-D'):
            for f in ('union','chosen'):
                tag='_'.join([g,'different-shared',v,f])
                focus.append(tag)
                print('effect',s,tag,*[round(100*out[tag][p],3)for p in ('mean','low','high')])
    csvfile(d/'perseed.csv',rows);csvfile(d/'scores.csv',scores)
    simultaneous(d,db,X,focus)
    print('complete',s,write(d/'complete.json',dict(inputs=proof,
        source={p:sha(ROOT/'src'/(p+'.py'))for p in ['pool439','skills399','repsummary','querystats']},
        files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(sys.argv[1])
