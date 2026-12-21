"""Reconstruct exact external predictions before any grade. No answers are needed here."""
from types import SimpleNamespace
import numpy as np,sys,time
from mms_plan import (source,version,checkpoint,inputs,modules,union,deliver,public,question,write,
        sha,KEYS,VIEWS,read,ROOT,OUT)
from api_bank import completed,verify
def spec(m,which,src,tag='a'):return SimpleNamespace(model='olmo'+str(m),which=which,source=src,tag=tag)
def suite(m):
    return [spec(m,k,'static')for k in KEYS]+[spec(m,'human',p+'-'+kind)for p in ('m','h')for kind in ('draw','uniform')]
def replay(q):
    tick=time.monotonic()
    name=version(q)
    loc=completed(name)
    data=read(loc/'done.json')
    assert version(SimpleNamespace(**read(loc/'args.json')))==name==data['name']
    hh=verify(loc,['lmcore.py']+[p.name for p in modules()if p.suffix=='.py'])
    assert all(sha(p)==sha(loc/'code'/p.name)==hh[p.name]for p in modules())
    assert data['counts']['train']==data['counts']['steps']==0
    adapter=checkpoint(q)
    assert (sha(adapter)if adapter else None)==data['adapter'] and data['readout']<.2
    bs=public(q.which,'full');n=loc/'nodes.npy'
    assert sha(n)==data['nodes']and data['requests']==list(bs)
    node=np.load(n);assert node.shape==(791,33)and np.isfinite(node).all()
    edges={};total=0;forecasts={}
    assert tuple(x['view']for x in data['views'])==(VIEWS if adapter is None else ('full',))
    for v in data['views']:
        view=v['view']
        assert v['files']==inputs(q,view)
        options,need,p=union(q,bs,node,view)
        e=loc/f'edges_{view}.npz'
        assert sha(e)==v['edges']and len(need)==v['required']
        ix=sorted(need-set(edges))
        with np.load(e)as arr:
            assert np.array_equal(arr['index'],np.asarray(ix).reshape(-1,3))
            assert len(ix)==v['new']==len(arr['values'])and np.isfinite(arr['values']).all()
            edges.update(zip(ix,arr['values']))
        detected=deliver(options,p,edges)
        fn=loc/f'forecasts_{view}.json'
        assert v['output']==sha(fn)and read(fn)==detected
        total+=len(detected)
        forecasts[view]=v['output']
    assert node.size+len(edges)==data['probes']
    result=dict(run=loc.name,config=vars(q),views=forecasts,probes=data['probes'],input=data['counts']['eval'],
                evaluated=total,wall=data['wall'],source=sha(loc/'done.json'))
    dest=OUT/(name+'_sealed.json')
    write(dest,result)
    print('reconstructed',name,total,data['probes'],round(time.monotonic()-tick,2),flush=True)
    return result
if __name__=='__main__':
    for m in sys.argv[1]:
        for x in suite(m):
            if len(sys.argv)<3 or x.source in sys.argv[2:]:replay(x)
