"""Evaluation of changing the dependence between calls with the same marginal laws."""
from share438 import *
from repsummary import readraw,csvfile,dump
from skills399 import simultaneous
PARS=('single','union','chosen','duplicate','miss','vote','first','distinct','prompt','output')
def case(s,k):
    a,r,h=setup(s,k)
    f=read(root(s,k))
    assert a.proof==f['proof']and set(f['panels'])==set(a.panels)
    q=read(a.d/'scores.json')
    assert all(sha(a.d/j)==b for j,b in q['files'].items())
    assert all(sha(ROOT/'src'/(p+'.py'))==b for p,b in q['code'].items())
    ids,tags,X=readraw(a.d);t={key:X[:,i]for i,key in enumerate(tags)}
    n=len(r['probe']);ids0=r['dev'];N=len(ids)
    assert [u for u,d in ids]==ids0
    Y={};proof=dict(choice=sha(root(s,k)),parent=sha(a.d/'scores.json'))
    for name,keys in a.panels.items():
        g,v=name.split('_')
        rules=f['panels'][name];assert rules['keys']==keys
        b=panel(a,r,name)
        assert set(rules['choices'])=={'first','vote','set'}
        ans={}
        z=np.stack([t[p]for p in keys],axis=1)
        assert z.shape==(N,3)and np.isin(z,[0,1]).all()
        w=fit(b,'set');assert np.allclose(w['w'],rules['rules']['set']['w'],atol=.0001)
        for label,policy in rules['rules'].items():
            choice=deploy(b,label,w if label=='set'else policy)
            assert choice.tolist()==rules['choices'][label]
            ans[label]=z[np.arange(N),choice[n:]]
            if len(set(v))==1:assert np.array_equal(ans[label],t[v[0]+'_'+g+'_'+label])
        distinct=np.array([len(set(row)-{-1})for row in b.g[n:,0,:3]])
        cover=z.max(1);Q=dict(single=z.mean(1),union=cover,chosen=ans['set'],duplicate=z.sum(1)-cover,
                   miss=cover-ans['set'],vote=ans['vote'],first=ans['first'],distinct=distinct,
                   prompt=np.array([sum(a.body[key][u]['inp']for key in keys)for u in ids0]),
                   output=np.array([sum(a.body[key][u]['out']for key in keys)for u in ids0]))
        assert (Q['miss']>=0).all()
        for key,vals in Q.items():Y[name+'_'+key]=vals
    for g in ARCHS:
        def val(tag,key):return Y[g+'_'+tag+'_'+key]
        for label,allocation in COINS.items():
            assert all(sum(z[j]=='D'for z in allocation)*2==len(allocation)for j in range(3))
            for key in PARS:
                Y[g+'_'+label+'_'+key]=np.mean([val(z,key)for z in allocation],0)
                if label!='shared':
                    Y[g+'_'+label+'-shared_'+key]=val(label,key)-val('shared',key)
                    if key in ('single','prompt','output'):assert np.allclose(val(label+'-shared',key),0)
            if label!='shared':
                delta=lambda p:val(label+'-shared',p)
                assert np.allclose(delta('union'),-delta('duplicate'))
                assert np.allclose(delta('chosen'),delta('union')-delta('miss'))
                for key in ('union','chosen','vote'):
                    for base in ('DDD','MMM'):
                        Y[g+'_'+label+'-'+base+'_'+key]=val(label,key)-val(base,key)
    return ids,Y,proof
def run(s):
    for k in seeds(s):assert root(s,k).is_file()
    d=HERE/f'pooled{s}';d.mkdir(exist_ok=True)
    assert not (d/'complete.json').exists()
    proof={};source={};per=[];ref=None
    for k in seeds(s):
        ids,Y,h=case(s,k)
        if ref is None:ref=ids
        assert ref==ids
        source[k]=Y;proof[k]=h
        per.append(dict(size=s,seed=k,**{t:float(z.mean())for t,z in Y.items()}))
        print('seed',s,k,*[round(100*Y['DMX_first-shared_'+p].mean(),3)for p in ('union','chosen')])
    db=np.array([g for u,g in ids])
    x={t:np.mean([v[t]for v in source.values()],0)for t in Y}
    out=dump(d,'all',db,np.ones(len(db),bool),x)
    csvfile(d/'perseed.csv',per)
    scores=[dict(arch=g,assignment=v,**{p:out[g+'_'+v+'_'+p]['mean']for p in PARS})for g in ARCHS for v in TAGS+list(COINS)]
    csvfile(d/'scores.csv',scores)
    main=[g+'_first-shared_'+p for g in ARCHS for p in ('union','chosen')]
    simultaneous(d,db,x,main)
    for t in main:
        print('matched',s,t,*[round(100*out[t][p],3)for p in ('mean','low','high')])
    print('frozen',s,write(d/'complete.json',dict(results={t.name:sha(t)for t in d.glob('*.csv')},
            source=proof,code={k:sha(ROOT/'src'/(k+'.py'))for k in ['mix438','repsummary','querystats','skills399']})))
if __name__=='__main__':run(sys.argv[1])
