"""347. CPU audit of fitted, frozen, reset and swapped combinations for each training order."""
from mixorder import name,files,reference,prepared,origin,mixture,restore,subsets,sha,read,write,ROOT,sm,sc,variants,digest
import sys,gc,time,numpy as np,torch
def check(m,a,t):
    tic=time.monotonic();src,hist=origin(m,a,t)
    assert read(src/'transfer.json')['verify']==sha(src/'verified.json')
    assert read(src/'verified.json')['source']==sha(src/'complete.json')
    d,=[f for f in (ROOT/'runs').glob(name(m,a,t)+'_*')if(f/'complete.json').exists()]
    info=read(d/'complete.json')
    assert info['source']==sha(src/'complete.json')and info['t']==t
    enc=read(d/'hashes.json')
    for p in files():assert enc[p.name]==sha(p)==sha(d/'code'/p.name)
    with prepared(a,t)as order:
        b=sm.public(m,a)
        assert hist['order']==digest(order) and hist['base']==b.cert
        plans,y=restore(src,hist,'full')
        A=sc.positions(b.u,0,b.n,plans,'cpu')
        scale=variants()['full'][1]
        h,B=reference(src,hist)
        tables={};ev={}
        def verify(k,v):
            x,e,t,reg=sc.recover(b,v,b.n,scale)
            f=d/(k+'.json')
            assert sha(f)==info['plans'][k]
            assert read(f)==sc.propose(b.u,x+e,t,b.n,b.total)
            tables[k]=(sc.probability(A,x+e,t),reg)
        verify('BP',h);verify('full',B)
        for mask in subsets():
            verify('swap'+mask,mixture(h,B,mask))
            for kind in ['routed','fixed']:
                key=kind+mask
                z=info['states'][key]
                assert z['mask']==mask and z['which']==kind
                v=sc.state(d,key,z)
                verify(key,v)
                w=mixture(h,v,mask)
                on,reg=tables[key]
                if kind=='routed':
                    verify('reset'+mask,w);off=tables['reset'+mask][0]
                else:
                    assert all(abs(w[k]-v[k]).max()<1.e-6 for k in w)
                    off=on
                val=sc.measure(np.where(y==1,on,off),y,'bit')+reg
                err=max(abs(val-z['loss']),abs(val-v['trace'][-1,0]))
                assert err<1.e-5
                ev[key]=dict(error=err,hit=-on@y,fail=-np.log1p(-.9999*np.exp(off))@(1.-y),penalty=reg)
        assert set(tables)==set(info['plans'])and set(ev)==set(info['states'])
        record=dict(src=sha(d/'complete.json'),source=sha(src/'transfer.json'),code=sha(ROOT/'src'/'mixcheck.py'),losses=ev)
        print('checked',m,a,t,write(d/'verified.json',record),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    for t in sys.argv[3:]:
        check(*sys.argv[1:3],t)
        gc.collect()
