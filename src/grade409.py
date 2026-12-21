"""409. Require exact reproduction of proposed and committed decisions first, then assess each ablation."""
from drop409 import configs,deploy,sys,read,write,sha,ROOT,np
from all408 import record,csvfile,dump,OUT
from queryoracle import lookup,checks
def run(s,v,k):
    a=configs(s,v,k);d=a.path;z=read(d/'complete.json')
    assert not(d/'grade.json').exists()
    assert z['proof']==a.p and z['public']==sha(d/'actions.json')and z['fp']==sha(d/'signatures.json')
    data,F=deploy(a)
    assert data==read(d/'actions.json')and F==read(d/'signatures.json')
    print('replayed',s,v,k,flush=True)
    _,uid,_,past,h=record(s,v,k)
    truth,_=lookup('7',4)
    y=[]
    for (u,g),f in zip(uid,F):
        t=truth[u]
        y.append([int(t is not None and r is not None and r[t[0]]==t[1])for r in f])
    y=np.array(y);m=data['committed'];idx=np.arange(len(m))
    assert [z['uid']for z in m]==a.dev
    db=np.array([q[1]for q in uid])
    B=y[idx,np.array([z['base']for z in m])]
    K=y[:,:3].max(1)
    assert np.array_equal(B,past['base'])and np.array_equal(K,past['coverage'])
    rule=np.array([z['rule']for z in m])
    X=dict(base=B,coverage=K,available=np.array([int(z['available'])for z in m]))
    for key in m[0]['methods']:
        q=[z['methods'][key]for z in m]
        J=np.array([v['chosen']for v in q]);A=y[idx,J]
        pool=np.array([v['pool']for v in q]);U=y[idx[:,None],pool].max(1)*(1-K)
        cost=np.array([v['extra']for v in q])
        fx=dict(chosen=A,gain=A-B,fix=A*(1-B),harm=(1-A)*B,change=(J>=3).astype(int),added=U,cost=cost)
        assert np.all(fx['fix']<=U)and np.all(fx['change']*A==fx['fix'])
        if key=='all':
            for f,p in [('gain','gain'),('cost','extra'),('change','change'),('added','added')]:
                assert np.array_equal(fx[f],past['induced_prefix_4_'+p])
            assert np.all(fx['change']==(rule>=0))
        print('drop',s,v,k,key,*[int(t.sum())for t in fx.values()],flush=True)
        X.update({key+'_'+name:w for name,w in fx.items()})
    for key in m[0]['methods']:
        X['all-'+key]=X['all_chosen']-X[key+'_chosen']
    for item in ['gain','fix','harm','change']:
        X['contribution_'+item]=X['all_'+item]*(rule==1)
        X['remaining_'+item]=X['all_'+item]*(rule!=1)
    print('rule1',s,v,k,*[X['contribution_'+g].sum()for g in ['gain','fix','harm','change']],flush=True)
    dump(d,'effects',db,np.ones(len(db),bool),X)
    csvfile(d/'cases.csv',[dict(uid=u,db=db[i],rule=rule[i],**{g:int(t[i])for g,t in X.items()})for i,u in enumerate(a.dev)])
    print('measured',s,v,k,write(d/'grade.json',dict(source=sha(d/'complete.json'),grade=sha(ROOT/'src'/'grade409.py'),
        parent=h,private=checks('7',4),files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(*sys.argv[1:])

