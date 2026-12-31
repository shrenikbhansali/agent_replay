"""Independent checks of the allocation oracle and a complete empirical panel."""
from pathlib import Path
import os,time,json
import numpy as np
from rank2.menu import weights
from rank2.flow import direct,MenuFlow
from rank2.mt_eval import utility,group_weights
from rank2.mt_data import samples,metadata,ROOT,sha
from rank2.decision import save

def run(seed=70321):
    rng=np.random.default_rng(seed);error=[];duality=[];n=5
    for t in (2,3,4,5,6,7):
        for repeat in range(3):
            s=rng.integers(-2,3,size=(n,t,2))
            y=rng.integers(0,2+repeat*3,size=(n,t)).astype(float)
            w=rng.exponential(size=n);w/=w.sum()
            m=weights(s,list(range(1,t+1)))
            assert np.allclose(utility(s,y),np.einsum('nt,ntjk->nkj',y,m))
            for k in range(1,t+1):
                lp=MenuFlow(y,w,k)
                for p in m.transpose(2,3,0,1)[:,k-1]:
                    q=w@p
                    u=lp.solve(q)
                    assert u['upper']+1.e-9>=np.sum(p*y*w[:,None])
                    assert u['upper']+1.e-9>=q@(w@y)
                    duality.append(abs(u['flow']-u['upper']))
                    error.append(abs(direct(y,w,q,k)-u['upper']))
                canonical=weights(y[:,:,None],[k])[:,:,0,0]
                assert abs(lp.solve(w@canonical)['upper']-lp.oracle)<1.e-9
                # Only a strict fixed order yields a vertex. Equal splitting
                # of a tie can free mass for beneficial item-dependent swaps.
                fixed=weights(np.arange(t)[None,:,None],[k])[0,:,0,0]
                assert abs(lp.solve(fixed)['upper']-fixed@(w@y))<1.e-9
    flip=np.eye(2)
    half=np.array([.5,.5])
    assert abs(MenuFlow(flip,half,2).solve(half)['upper']-1.)<1.e-10 and half@(half@flip)==.5
    assert len(error)==162 and max(error)<1.e-9
    return dict(seed=seed,n=len(error),err=max(error),gap=max(duality))

def speed():
    m=metadata()
    panel=max((x for x in samples('assess',meta=m) if x.unit=='esa'),key=lambda x:len(x.indices)*len(x.systems)**2)
    z=json.loads((ROOT/'rank2/evidence/menu_main.json').read_text())['panels'][panel.key]
    out={}
    for k in (len(panel.systems),8,4,2):
        start=time.monotonic()
        lp=MenuFlow(panel.grade(),group_weights(panel.groups),k)
        j=z['choices']['Pair']
        q=np.array(z['raw_share'][j][k-1])
        r=lp.solve(q)
        r['seconds']=time.monotonic()-start
        print('flow',panel.key,k,r['arcs'],r['upper'],r['seconds'],flush=True)
        out[k]=r
    return dict(panel=panel.key,results=out)
if __name__=='__main__':
    result=run()
    print('tests',result,flush=True)
    z=dict(job=os.environ['SLURM_JOB_ID'],tests=result,code={k:sha(ROOT/'rank2'/k) for k in
         ('flow.py','flow_test.py','menu.py')},diagnostic=speed())
    save(Path(os.environ['RANK_PRIVATE'])/'flow_test.json',z)
    print('PASS')
