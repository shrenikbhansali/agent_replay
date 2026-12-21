"""401. Reconstruct public transformations and choices in a new process before grading."""
from control401 import init,destination,produce,sha,read,write,ROOT,np,sys
from queryoracle import lookup,checks
from querystats import dump,csvfile
from skills399 import table
def labels(a):
    d=destination(a);z=read(d/'complete.json')
    assert z['inputs']==a.p and z['docs']==sha(d/'public.json')and z['comparison']==sha(d/'signatures.json')
    r,f=produce(a)
    assert r==read(d/'public.json')and f==read(d/'signatures.json')
    print('reconstructed',a.s,a.variant,a.k,flush=True)
    uid,b,h=table(a.s,a.variant,a.k);ids=a.dev
    assert [u for u,g in uid]==ids
    db=np.array([g for u,g in uid])
    t,_=lookup('7',4)
    y=np.array([[int(t[u]is not None and q is not None and q[t[u][0]]==t[u][1])for q in f[u]]for u in ids])
    K=y[:,:3].max(1);idx=np.arange(len(ids))
    B=y[idx,np.array(a.result['base']['action'][a.n:])]
    assert np.array_equal(B,b['base'])and np.array_equal(K,b['base_coverage'])
    data=dict(base=B,extraLM=b['fourth'],coverage=K)
    for key,q in r['choices'].items():
        label=key.replace('_prefix_prefix_', '_prefix_').replace('_hand_hand_', '_hand_')
        J=np.array([v['send']for v in q])
        Z=np.array([v['pool']for v in q])
        U=np.maximum(K,y[idx[:,None],Z].max(1))
        val=y[idx,J]
        if label=='prior_prefix_4':
            assert np.array_equal(val,b['prefix_gate_chosen'])
            assert np.array_equal(U-K,b['access'])
        elif label=='frequent_prefix_4':assert np.array_equal(U,b['often_coverage'])
        cost=np.array([v['extra']for v in q])
        z=J>=3
        fixed=val*(1-B);harm=B*(1-val)
        assert np.all(z*val==fixed)and np.all(fixed+harm<=z)and np.all(fixed<=U-K)
        fx=dict(chosen=val,gain=val-B,recovered=fixed,lost=harm,change=z.astype(int),
                added=U-K,extra=cost,overfourth=val-b['fourth'])
        print('control',a.s,a.variant,a.k,label,*[int(x.sum())for x in fx.values()],flush=True)
        data.update({label+'_'+t:w for t,w in fx.items()})
    for j in (1,4):
        pairs=[('learned_prefix','fixed_prefix'),('learned_hand','fixed_hand'),('learned_prefix','fixed_hand'),
               ('learned_prefix','prior_prefix'),('fixed_prefix','fixed_hand'),('prior_prefix','prior_hand'),('learned_prefix','learned_hand')]
        for s,v in pairs:
            for t in ('chosen','added','extra'):
                pre=f'_{j}_{t}'
                data[s+'-'+v+pre]=data[s+pre]-data[v+pre]
    return db,data,h
def run(s,v,k):
    a=init(s,v,k);d=destination(a);assert not (d/'measured.json').exists()
    db,data,h=labels(a)
    dump(d,'effects',db,np.ones(len(db),bool),data)
    csvfile(d/'cases.csv',[dict(uid=u,db=db[i],**{k:int(q[i])for k,q in data.items()})for i,u in enumerate(a.dev)])
    print('frozen',s,v,k,write(d/'measured.json',dict(input=sha(d/'complete.json'),grade=sha(ROOT/'src'/'grade401.py'),
          parent=h,private=checks('7',4),files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(*sys.argv[1:])
