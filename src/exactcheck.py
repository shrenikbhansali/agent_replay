"""346. Reconstruct both branches of the loss in actual component coordinates on CPU."""
from exactfit import files,root,slot,masks,history,restore,located
from structcheck import ROOT,public,read,write,sha,state,variants,positions,propose,recover,probability,measure,truth
import torch,numpy as np,sys,time
def spot(m,a,tag):
    d,=[d for d in (ROOT/'runs').glob(root(m,a,tag)+'_*') if(d/'complete.json').exists()]
    return d
def run(m,a,tag):
    torch.set_num_threads(3)
    tic=time.monotonic()
    d=spot(m,a,tag)
    cfg=read(d/'complete.json')
    assert (cfg['m'],cfg['a'],cfg['tag'])==(m,a,tag)
    manifest=read(d/'hashes.json')
    for f in files():assert manifest[f.name]==sha(f)==sha(d/'code'/f.name)
    log=history(m,a,'first')
    prior=located(m,a,'orig')
    assert cfg['origin']==sha(log[0]/'verified.json')and cfg['prev']==sha(prior/'verified.json')
    b=public(m,a)
    assert b.cert==cfg['base']
    out={}
    for row in ['hit','full']:
        plans,y=restore(*log,row)
        assert np.array_equal(truth(b.z,plans,'stream'),y)and list(plans)==b.z['train']
        A=positions(b.u,0,b.n,plans,'cpu')
        scal=variants()['hit'][1]
        for mask in masks():
            key=row+'_'+mask
            info=cfg['cases'][key];assert(info['row'],info['mask'])==(row,mask)
            theta=state(d,key,info)
            if mask=='000':h=theta
            val={k:(h[k]if mask[slot(k)]=='0'else theta[k])for k in theta if k!='trace'}
            x,r,t,pen=recover(b,theta,b.n,scal)
            x2,r2,t2,_=recover(b,val,b.n,scal,high=b.n)
            p=probability(A,x+r,t)
            q=probability(A,x2+r2,t2)
            f=d/(key+'_plandev.json');assert sha(f)==info['dev']and read(f)==propose(b.u,x+r,t,b.n,b.total)
            loss=measure(np.where(y>0,p,q),y,'hit'if mask=='000'else'bit')
            if mask in ('000','111'):
                old=row+('_hit'if mask=='000'else'_full')
                f0=prior/(old+'_plandev.json')
                assert read(prior/'complete.json')['cases'][old]['dev']==sha(f0)and list(read(f))==list(read(f0))
            value=loss+pen;err=abs(value-info['objective'])
            assert err<1.e-5 and abs(value-theta['trace'][-1,0])<1.e-5
            out[key]=dict(error=err,positive=measure(p,y,'hit'),negative=measure(q,y,'bit')-measure(q,y,'hit'),penalty=pen)
            print('audited',key,round(value,3),round(time.monotonic()-tic,1),flush=True)
    assert list(cfg['cases'])==list(out)
    write(d/'verified.json',dict(src=sha(d/'complete.json'),code=sha(ROOT/'src'/'exactcheck.py'),terms=out))
    print('validated',m,a,tag,len(out),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
