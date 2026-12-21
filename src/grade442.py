"""Matched inference for modeling practice and memory on the two tool-planning domains."""
from seed442 import *
from grade440 import SETS
from score420 import private,checktruth,csvfile
from pool420 import bands,case
from collections import Counter
PARS=('single','union','chosen','duplicate','miss','vote','prompt','output','valid','anyvalid','validwrong')
def grade(s):
    x=collect(s);rec=read(path(s))
    assert rec['proof']==x.proof and set(rec['calls'])==set(ARCH)
    # Verify the frozen rule before opening the already graded tables.
    for g in ARCH:
        for u,v in PAIRS:
            b=panel(x,g,u,v);r=rec['calls'][g][key(u,v)]
            w=fit(b,'set')
            assert np.allclose(w['w'],r['fit']['w'],atol=1.e-5)
            for h,rule in [('set',w),('vote',dict(rule='vote012'))]:
                assert deploy(b,h,rule).tolist()==r['choices'][h]
        print('verified',s,g,flush=True)
    y,groups=private(x.p)
    ids=x.p['probe']+x.p['dev'];n=len(x.p['probe']);N=len(ids)
    ref=[(u,groups[u])for u in x.p['dev']]
    rows=np.arange(N)
    parent={}
    for k in SEEDS:
        names,table,receipt=case(s,k)
        assert names==ref
        parent[k]=dict(table=table,proof=receipt)
    out={};cells=[]
    for g in ARCH:
        vals={}
        for u,v in PAIRS:
            b=panel(x,g,u,v)
            r=rec['calls'][g][key(u,v)]
            records=[x.raw[int(m[1])][m[0]+'.'+h]for m,h in zip([u,v,v],g)]
            arr=np.array([[int(R[i][0]==y[i])for R in records]for i in ids])
            assert (arr<=b.valid).all()
            checktruth(b.t,arr[:n])
            cost=np.array([[R[i][1:3]for R in records]for i in ids]).sum(1)
            cover=arr.max(1);chosen=arr[rows,r['choices']['set']];vote=arr[rows,r['choices']['vote']]
            valid=b.valid.any(1).astype(int);assert (valid>=cover).all()
            vals[u,v]={p:row[n:]for p,row in dict(single=arr.mean(1),union=cover,chosen=chosen,
                duplicate=arr.sum(1)-cover,miss=cover-chosen,vote=vote,prompt=cost[:,0],output=cost[:,1],
                valid=b.valid.sum(1),anyvalid=valid,validwrong=valid-cover).items()}
            if u==v:
                Y=parent[SEEDS[int(u[1])]]['table']
                for p in ('single','union','chosen','valid','anyvalid','vote'):
                    assert np.allclose(Y[g+'_'+u[0]+'_'+p],vals[u,v][p])
            cells.append(dict(arch=g,greedy=u,other=v,**{p:z.mean()for p,z in vals[u,v].items()}))
        Z={}
        for label,pairs in SETS.items():
            if label.startswith(('same','cross')):
                assert all(Counter(q[j]for q in pairs)==Counter({c:len(pairs)//6 for c in NAMES})for j in range(2))
            Z[label]={p:np.mean([vals[u,v][p]for u,v in pairs],0)for p in PARS}
        for first,second,name in [
              ('cross_apart','same_apart','context_apart'),('cross_paired','same_paired','context_paired'),
              ('cross_apart','cross_paired','seed_cross'),('same_apart','same_paired','seed_same'),
              ('context_apart','context_paired','interaction')]:
            z=Z[name]={p:Z[first][p]-Z[second][p]for p in PARS}
            for p in ('single','prompt','output','valid'):assert np.allclose(z[p],0)
            assert np.allclose(z['union'],-z['duplicate'])and np.allclose(z['chosen'],z['union']-z['miss'])
            assert np.allclose(z['union'],z['anyvalid']-z['validwrong'])
        for v in 'DM':
            Z['vs_'+v]={p:Z['cross_apart'][p]-Z[v+'_same_apart'][p]for p in PARS}
        for label,raw in Z.items():
            for p,z in raw.items():out[g+'_'+label+'_'+p]=z
    d=HERE/f'grade{s}';d.mkdir(exist_ok=True);assert not (d/'complete.json').exists()
    result=bands(ref,out)
    csvfile(d/'all.csv',result);csvfile(d/'cells.csv',cells)
    for r in result:
        if r['contrast']in [g+'_context_apart_'+h for g in ARCH for h in ('union','chosen','anyvalid')]:
            print('effect',s,r['area'],r['contrast'],*[round(100*r[p],3)for p in ('mean','low','high')])
    print('complete',s,write(d/'complete.json',dict(parent={k:r['proof']for k,r in parent.items()},
         decisions=sha(path(s)),output={p.name:sha(p)for p in d.glob('*.csv')},
         code={p:sha(ROOT/'src'/(p+'.py'))for p in ['grade442','grade440','score420','pool420']})))
if __name__=='__main__':grade(sys.argv[1])
