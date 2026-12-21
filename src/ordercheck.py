"""344. CPU replay plus independent alignment of each shuffled public input block."""
from orderfit import prepared,ROOT,law,sm,sc,replace,files,name,sha,read,write,digest,restore,design,indexof,variants
import numpy as np,torch,time,sys,gc,math
def verify_inputs(a,t):
    z,T=law.load(a)
    oldnames=z['train']+z['dev'];oldidx={u:i for i,u in enumerate(oldnames)}
    Z,U=sm.load(a)
    assert Z['dev']==z['dev'] and sorted(Z['train'])==sorted(z['train'])
    newnames=Z['train']+Z['dev'];j=np.asarray([oldidx[u]for u in newnames])
    assert np.array_equal(U['gram'],T['gram'][j][:,j[:len(Z['train'])]])
    def blocks(table):
        n=table['length'];size=(n+4)**2
        total=np.cumsum(np.r_[0,size])
        edge=table['role']==2
        ns=np.bincount(np.repeat(np.arange(len(n)),size)[edge],minlength=len(n))
        cuts=[total,total,total,np.cumsum(np.r_[0,n+4]),np.cumsum(np.r_[0,ns]),
              np.cumsum([0]+[math.comb(int(k+4),int(k))for k in n])]
        return {key:[table[key][k:l] for k,l in zip(c[:-1],c[1:])]for key,c in zip(['role','ID','lexical','nodes','edges','mask'],cuts)}
    old,new=blocks(T),blocks(U)
    for k in old:
        assert all(np.array_equal(old[k][i],item)for i,item in zip(j,new[k]))
def run(m,a,t):
    tic=time.monotonic()
    with prepared(a,t)as ids,replace(sc,sources=files,name=name):
        d=sc.location(m,a,t)
        verify_inputs(a,t)
        cfg=read(d/'complete.json');assert digest(ids)==cfg['order']
        if not(d/'verified.json').exists():sc.audit(m,a,t)
        assert read(d/'verified.json')['source']==sha(d/'complete.json')
        b=sm.public(m,a)
        checked={};scale=variants()['hit'][1]
        positive={}
        plans,y=restore(d,cfg,'hit')
        positive['hit']=digest([u for u,v in zip(plans,y)if v])
        for key,k,p,y in design(b,d,cfg,indexof(t)):
            row=cfg['extra'][key]
            expected=digest([u for u,l in zip(p,y)if l])
            assert k==row['method']and int(y.sum())==row['hits']and expected==row['accepted']
            if 'alias'in row:
                assert k=='hit'and positive[row['alias']]==expected
                f=d/(row['alias']+'_plandev.json')
                assert row['dev']==sha(f)
                checked[key]=0.
            else:
                val=sc.state(d,key,row)
                x,e,h,reg=sc.recover(b,val,b.n,scale)
                A=sc.positions(b.u,0,b.n,p,'cpu')
                loss=sc.measure(sc.probability(A,x+e,h),y,k)+reg
                assert abs(val['trace'][-1,0]-loss)<1.e-5
                err=abs(row['objective']-loss);assert err<1.e-5
                f=d/(key+'_plandev.json')
                assert row['dev']==sha(f) and read(f)==sc.propose(b.u,x+e,h,b.n,b.total)
                checked[key]=err
            if k=='hit':positive[key]=expected
        assert list(cfg['extra'])==list(checked)
        write(d/'transfer.json',dict(code=sha(ROOT/'src'/'ordercheck.py'),verify=sha(d/'verified.json'),checked=checked))
        print('valid',m,a,t,round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='dry':
        for a in ['m','h']:
            with prepared(a,'0_v1')as ids:
                verify_inputs(a,'0_v1')
                agent=sm.Server('1',a,'cpu')
                b=agent.b
                assert b.z['train']==ids
                p=sm.propose(b.u,b.initial,b.primary,0,b.prefix[0])
                print('public dry',a,len(p),digest(ids),flush=True)
            del b,agent
            gc.collect()
    else:
        for t in sys.argv[3:]:
            run(*sys.argv[1:3],t)
            gc.collect()
