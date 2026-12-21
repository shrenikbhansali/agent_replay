"""406. Freeze and exactly repeat the proposals, execution, and choices before any label access."""
import sys,subprocess,hashlib
from pathlib import Path
def run(s,v,k):
    from propose406 import init,design,read,write,sha,ROOT,np
    from queryoracle import lookup,checks
    from pool401 import unpack
    from querystats import csvfile,dump
    a=init(s,v,k);d=a.dest;z=read(d/'complete.json')
    assert not(d/'measured.json').exists()
    assert z['inputs']==a.p and z['docs']==sha(d/'public.json')and z['comparison']==sha(d/'signatures.json')
    r,f=design(a)
    assert r==read(d/'public.json')and f==read(d/'signatures.json')
    print('reconstructed',s,v,k,flush=True)
    uid,b,h,time=unpack(s,v,k);ids=a.dev
    assert [u for u,g in uid]==ids
    db=np.array([g for u,g in uid])
    t,_=lookup('7',4)
    y=np.array([[int(t[u]is not None and q is not None and q[t[u][0]]==t[u][1])for q in f[u]]for u in ids])
    idx=np.arange(len(ids));B=y[idx,np.array(a.result['base']['action'][a.n:])];K=y[:,:3].max(1)
    assert np.array_equal(B,b['base'])
    data=dict(base=B,fourth=b['fourth'],coverage=K)
    common=np.array([r['cover'][u]+[False]*(4-len(r['cover'][u]))for u in ids],int)
    for label,q in r['choices'].items():
        J=np.array([t['send']for t in q]);Z=np.array([t['pool']for t in q])
        V=y[idx[:,None],Z];U=np.maximum(K,V.max(1))
        val=y[idx,J];cost=np.array([t['extra']for t in q]);z=J>=3
        fixed=val*(1-B);harm=B*(1-val)
        assert np.all(z*val==fixed)and np.all(fixed+harm<=z)and np.all(fixed<=U-K)
        fx=dict(chosen=val,gain=val-B,recovered=fixed,lost=harm,change=z.astype(int),
                added=U-K,extra=cost,overfourth=val-b['fourth'])
        if label.startswith('induced_'):
            original=label.replace('induced_','prior_')
            assert all(np.array_equal(w,b[original+'_'+tag])for tag,w in fx.items())
            n=V.shape[1]
            exclusive=(1-common[idx,np.maximum(J-3,0)])*z
            fx.update(unique=(U-K)*(1-(V*common[:,:n]).max(1)),newwin=exclusive*fixed,
                newharm=exclusive*harm,newnet=exclusive*(val-B),newsend=exclusive)
        print('outcome',s,v,k,label,*[int(x.sum())for x in fx.values()],flush=True)
        data.update({label+'_'+t:w for t,w in fx.items()})
    for lab in ('induced','manual'):
        for p in ['prefix','hand']:
            for n in [1,4]:
                for alt in (['manual','frequency']if lab=='induced'else['simple']):
                    for item in ['chosen','added','extra']:
                        g=f'_{p}_{n}_{item}'
                        data[lab+'-'+alt+g]=data[lab+g]-data[alt+g]
    for p in ['prefix','hand']:
        for n in [1,4]:
            g=f'_{p}_{n}_chosen'
            data['manual-fixed'+g]=data['manual'+g]-b['fixed'+g]
            data['induced_prefix-manual_hand_'+str(n)]=data[f'induced_prefix_{n}_chosen']-data[f'manual_hand_{n}_chosen']
    dump(d,'effects',db,np.ones(len(db),bool),data)
    csvfile(d/'cases.csv',[dict(uid=u,db=db[i],**{k:int(q[i])for k,q in data.items()})for i,u in enumerate(a.dev)])
    print('evaluated',s,v,k,write(d/'measured.json',dict(input=sha(d/'complete.json'),grade=sha(ROOT/'src'/'assess406.py'),
          parent=h,private=checks('7',4),files={p.name:sha(p)for p in d.glob('*.csv')})),flush=True)
def several(s,v,ks):
    folder=Path(__file__).resolve().parent
    for k in ks:
        assert k in ('3731','3732','3733')and v in 'DM'and s in ('7','1')
        for file,opt in [('propose406',[]),('assess406',['check'])]:
            p=folder/(file+'.py')
            print('step',file,s,v,k,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
            subprocess.run([sys.executable,str(p),*opt,s,v,k],check=True)
        print('verified',s,v,k,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':run(*sys.argv[2:])
    else:several(*sys.argv[1:3],sys.argv[3:])

